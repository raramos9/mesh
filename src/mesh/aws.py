from __future__ import annotations

import json
import os
import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import boto3
from botocore.exceptions import ClientError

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
    root_gb: int
    max_procs: int
    docker_args: str


AMI = "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-"
GPU_AMI = "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-amazon-linux-2023/latest/ami-id"
GP3_USD_PER_GB_HOUR = 0.08 / 730


def _platform(
    instance_type: str, ami_parameter: str, image_tag: str, on_demand_usd: float, root_gb: int, max_procs: int, docker_args: str = ""
) -> Platform:
    return Platform(instance_type, ami_parameter, image_tag, on_demand_usd + root_gb * GP3_USD_PER_GB_HOUR, root_gb, max_procs, docker_args)


PLATFORMS = {
    ("aloha", "cpu"): _platform("c7g.xlarge", AMI + "arm64", "aloha", 0.145, 40, 4),
    ("libero", "cpu"): _platform("c7i.2xlarge", AMI + "x86_64", "libero", 0.357, 40, 4),
    ("libero", "cuda"): _platform(
        "g6.xlarge", GPU_AMI, "libero-cuda", 0.8048, 100, 3, "--gpus all -e NVIDIA_DRIVER_CAPABILITIES=all"
    ),
}


def platform(run) -> Platform:
    return PLATFORMS[(run.env, run.device)]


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


def newest_image_digest(image_details: list[dict], image_tag: str) -> str | None:
    pattern = re.compile(rf"{re.escape(image_tag)}-r\d+")
    images = [i for i in image_details if any(pattern.fullmatch(tag) for tag in i.get("imageTags", []))]
    return max(images, key=lambda i: i["imagePushedAt"])["imageDigest"] if images else None


def latest_image(s: Stack, platform: Platform) -> str:
    ecr = boto3.client("ecr", region_name=REGION)
    name = s.image_repository.split("/", 1)[1]
    pages = ecr.get_paginator("describe_images").paginate(repositoryName=name, filter={"tagStatus": "TAGGED"})
    digest = newest_image_digest([i for page in pages for i in page["imageDetails"]], platform.image_tag)
    if digest is None:
        raise RuntimeError(f"no image tagged {platform.image_tag}-rN in {s.image_repository}")
    return f"{s.image_repository}@{digest}"


def user_data(s: Stack, tag: str, image: str, command: str, minutes: int, docker_args: str = "") -> str:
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
docker run --rm --name mesh-worker --network host {docker_args} \\
  -e AWS_DEFAULT_REGION={REGION} -e MESH_IMAGE={image} -e LP_NUM_THREADS=1 \\
  -e MESH_DB_HOST={s.database_host} -e MESH_DB_SECRET_ARN={s.worker_database_secret_arn} \\
  {image} {command} --bucket {s.video_bucket}
echo "worker exited with $?"
dmesg -T | grep -iE "out of memory|killed process" || true
token=$(curl -s -X PUT -H "X-aws-ec2-metadata-token-ttl-seconds: 60" http://169.254.169.254/latest/api/token)
instance=$(curl -s -H "X-aws-ec2-metadata-token: $token" http://169.254.169.254/latest/meta-data/instance-id)
aws s3 cp --region {REGION} /var/log/mesh-worker.log {log}$instance.log
shutdown -h now
"""


def check_procs(platform: Platform, procs: int) -> None:
    if not 1 <= procs <= platform.max_procs:
        raise SystemExit(f"{platform.instance_type} runs 1 to {platform.max_procs} worker processes, not {procs}; more run out of memory")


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
    subnets = ec2.describe_subnets(Filters=[{"Name": "default-for-az", "Values": ["true"]}])["Subnets"]
    reply = run_in_any_zone(
        ec2,
        [subnet["SubnetId"] for subnet in sorted(subnets, key=lambda subnet: subnet["AvailabilityZone"])],
        ImageId=ami,
        InstanceType=platform.instance_type,
        MinCount=machines,
        MaxCount=machines,
        IamInstanceProfile={"Arn": s.worker_profile_arn},
        SecurityGroupIds=[s.worker_security_group_id],
        BlockDeviceMappings=[{"DeviceName": "/dev/xvda", "Ebs": {"VolumeSize": platform.root_gb, "VolumeType": "gp3", "DeleteOnTermination": True}}],
        UserData=user_data(s, tag, image, command, minutes, platform.docker_args),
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


NO_CAPACITY = {"InsufficientInstanceCapacity", "Unsupported"}


def run_in_any_zone(ec2, subnet_ids: list[str], **params) -> dict:
    for subnet_id in subnet_ids:
        try:
            return ec2.run_instances(SubnetId=subnet_id, **params)
        except ClientError as e:
            if e.response["Error"]["Code"] not in NO_CAPACITY or subnet_id == subnet_ids[-1]:
                raise
    raise ValueError("no subnets to launch in")


def instances(run_id: str) -> list[dict]:
    ec2 = boto3.client("ec2", region_name=REGION)
    pages = ec2.get_paginator("describe_instances").paginate(
        Filters=[{"Name": "tag:mesh-run", "Values": [run_id]}]
    )
    return [i for page in pages for r in page["Reservations"] for i in r["Instances"]]
