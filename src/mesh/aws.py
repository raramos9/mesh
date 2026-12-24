from __future__ import annotations

import json
import os
import shlex
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import boto3

REGION = "us-east-1"
STACK = "mesh"
MAX_MACHINES = 8
MAX_MINUTES = 150
RDS_CA = Path(__file__).with_name("rds-ca.pem")


@dataclass(frozen=True)
class Platform:
    instance_type: str
    ami_parameter: str
    image_tag: str
    hourly_usd: float


AMI = "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-"
ROOT_GB = 40
GP3_USD_PER_GB_HOUR = 0.08 / 730
PLATFORMS = {
    "aloha": Platform("c7g.xlarge", AMI + "arm64", "aloha", 0.145 + ROOT_GB * GP3_USD_PER_GB_HOUR),
    "libero": Platform("c7i.2xlarge", AMI + "x86_64", "libero", 0.357 + ROOT_GB * GP3_USD_PER_GB_HOUR),
}


@dataclass(frozen=True)
class Stack:
    database_host: str
    database_secret_arn: str
    worker_database_secret_arn: str
    video_bucket: str
    image_repository: str
    worker_profile_arn: str
    worker_security_group_id: str


def stack() -> Stack:
    cf = boto3.client("cloudformation", region_name=REGION)
    outputs = cf.describe_stacks(StackName=STACK)["Stacks"][0]["Outputs"]
    by_key = {o["OutputKey"]: o["OutputValue"] for o in outputs}
    return Stack(
        database_host=by_key["DatabaseHost"],
        database_secret_arn=by_key["DatabaseSecretArn"],
        worker_database_secret_arn=by_key["WorkerDatabaseSecretArn"],
        video_bucket=by_key["VideoBucket"],
        image_repository=by_key["ImageRepository"],
        worker_profile_arn=by_key["WorkerProfileArn"],
        worker_security_group_id=by_key["WorkerSecurityGroupId"],
    )


def credentials(secret_arn: str) -> tuple[str, str]:
    secret = boto3.client("secretsmanager", region_name=REGION).get_secret_value(SecretId=secret_arn)
    creds = json.loads(secret["SecretString"])
    return creds["username"], creds["password"]


def database_url(host: str, secret_arn: str) -> str:
    user, password = credentials(secret_arn)
    return (
        f"postgresql://{quote(user)}:{quote(password, safe='')}@{host}:5432/mesh"
        f"?sslmode=verify-full&sslrootcert={RDS_CA}"
    )


def resolve_database_url() -> str:
    if url := os.environ.get("MESH_DB"):
        return url
    if os.environ.get("MESH_DB_SECRET_ARN"):
        return database_url(os.environ["MESH_DB_HOST"], os.environ["MESH_DB_SECRET_ARN"])
    s = stack()
    return database_url(s.database_host, s.database_secret_arn)


def worker_password() -> str | None:
    if os.environ.get("MESH_DB"):
        return None
    return credentials(stack().worker_database_secret_arn)[1]


def latest_image(s: Stack, platform: Platform) -> str:
    ecr = boto3.client("ecr", region_name=REGION)
    name = s.image_repository.split("/", 1)[1]
    pages = ecr.get_paginator("describe_images").paginate(repositoryName=name, filter={"tagStatus": "TAGGED"})
    images = [
        i for page in pages for i in page["imageDetails"]
        if any(tag.startswith(f"{platform.image_tag}-") for tag in i.get("imageTags", []))
    ]
    if not images:
        raise RuntimeError(f"no image tagged {platform.image_tag}-* in {s.image_repository}")
    newest = max(images, key=lambda i: i["imagePushedAt"])
    return f"{s.image_repository}@{newest['imageDigest']}"


def user_data(s: Stack, tag: str, image: str, command: str, minutes: int) -> str:
    registry = s.image_repository.split("/", 1)[0]
    log = shlex.quote(f"s3://{s.video_bucket}/logs/{tag}/")
    return f"""#!/bin/bash
exec > /var/log/mesh-worker.log 2>&1
shutdown -h +{minutes + 2}
(sleep {minutes * 60}; docker stop --time 30 mesh-worker) &
dnf install -y docker
systemctl start docker
aws ecr get-login-password --region {REGION} | docker login --username AWS --password-stdin {registry}
docker pull {image}
docker run --rm --name mesh-worker --network host \\
  -e AWS_DEFAULT_REGION={REGION} -e MESH_IMAGE={image} -e LP_NUM_THREADS=1 \\
  -e MESH_DB_HOST={s.database_host} -e MESH_DB_SECRET_ARN={s.worker_database_secret_arn} \\
  {image} {command} --bucket {s.video_bucket}
echo "worker exited with $?"
token=$(curl -s -X PUT -H "X-aws-ec2-metadata-token-ttl-seconds: 60" http://169.254.169.254/latest/api/token)
instance=$(curl -s -H "X-aws-ec2-metadata-token: $token" http://169.254.169.254/latest/meta-data/instance-id)
aws s3 cp --region {REGION} /var/log/mesh-worker.log {log}$instance.log
shutdown -h now
"""


def worker_command(run_id: str, procs: int) -> str:
    return f"worker --run-id {shlex.quote(run_id)} --procs {procs}"


def replay_command(trial_ids: list[str], procs: int) -> str:
    return shlex.join(["replay", *trial_ids, "--procs", str(procs)])


def start(tag: str, platform: Platform, machines: int, command: str, minutes: int) -> list[str]:
    if not 1 <= machines <= MAX_MACHINES:
        raise ValueError(f"machines must be between 1 and {MAX_MACHINES}")
    s = stack()
    image = latest_image(s, platform)
    ami = boto3.client("ssm", region_name=REGION).get_parameter(Name=platform.ami_parameter)["Parameter"]["Value"]
    ec2 = boto3.client("ec2", region_name=REGION)
    reply = ec2.run_instances(
        ImageId=ami,
        InstanceType=platform.instance_type,
        MinCount=machines,
        MaxCount=machines,
        IamInstanceProfile={"Arn": s.worker_profile_arn},
        SecurityGroupIds=[s.worker_security_group_id],
        BlockDeviceMappings=[{"DeviceName": "/dev/xvda", "Ebs": {"VolumeSize": ROOT_GB, "VolumeType": "gp3", "DeleteOnTermination": True}}],
        UserData=user_data(s, tag, image, command, minutes),
        InstanceInitiatedShutdownBehavior="terminate",
        InstanceMarketOptions={
            "MarketType": "spot",
            "SpotOptions": {"SpotInstanceType": "one-time", "InstanceInterruptionBehavior": "terminate"},
        },
        MetadataOptions={"HttpTokens": "required", "HttpPutResponseHopLimit": 2},
        TagSpecifications=[
            {"ResourceType": "instance", "Tags": [{"Key": "mesh-run", "Value": tag}, {"Key": "Name", "Value": f"mesh-{tag}"}]}
        ],
    )
    return [i["InstanceId"] for i in reply["Instances"]]


def instances(run_id: str) -> list[dict]:
    ec2 = boto3.client("ec2", region_name=REGION)
    pages = ec2.get_paginator("describe_instances").paginate(
        Filters=[{"Name": "tag:mesh-run", "Values": [run_id]}]
    )
    return [i for page in pages for r in page["Reservations"] for i in r["Instances"]]
