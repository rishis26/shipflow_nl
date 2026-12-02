from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from catalogue_loader import CatalogueBundle

REGIONS = [
    "us-east-1",
    "us-east-2",
    "us-west-1",
    "us-west-2",
    "eu-west-1",
    "eu-central-1",
    "ap-south-1",
    "ap-southeast-1",
]

# Imperative/request prefixes only applied to templates with allow_prefix=True.
SPLIT_PREFIXES = {
    "train": ["", "please ", "can you ", "I want to "],
    "valid": ["", "could you ", "I would like to "],
    "test": ["", "kindly ", "help me "],
}

# Strictly disjoint synthetic entity words and number ranges per split.
SPLIT_POOLS = {
    "train": [
        "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
        "india", "juliet", "oscar", "papa", "quebec", "romeo", "xray", "zulu",
    ],
    "valid": [
        "kilo", "lima", "mike", "november", "amber", "cobalt", "quartz", "velvet",
    ],
    "test": [
        "sierra", "tango", "uniform", "victor", "cedar", "maple", "granite", "slate",
    ],
}

SPLIT_NUMS = {
    "train": list(range(101, 131)),
    "valid": list(range(201, 221)),
    "test": list(range(301, 321)),
}


@dataclass(frozen=True)
class GeneratedExample:
    operation_key: str
    split: str
    template_id: str
    scenario: str
    user_text: str
    answer: dict[str, Any]


# Template tuple:
# (tpl_id, allow_prefix, body, params, eff_region, needs_clar, missing_fields, clar_q)
TemplateRow = tuple[str, bool, str, dict[str, Any], str | None, bool, list[str], str | None]


def _make_answer(
    service: str,
    operation: str,
    region: str | None,
    params: dict[str, Any],
    *,
    needs_clarification: bool = False,
    missing_fields: list[str] | None = None,
    clarification_question: str | None = None,
) -> dict[str, Any]:
    return {
        "service": service,
        "operation": operation,
        "region": region,
        "params": params,
        "needs_clarification": needs_clarification,
        "missing_fields": missing_fields or [],
        "clarification_question": clarification_question,
    }


def _synth_values(split: str, rng: random.Random) -> dict[str, Any]:
    word = rng.choice(SPLIT_POOLS[split])
    num = rng.choice(SPLIT_NUMS[split])
    tag = f"{word}-{num}"
    return {
        "tag": tag,
        "instance_id": f"i-example-{tag}",
        "volume_id": f"vol-example-{tag}",
        "sg_id": f"sg-example-{tag}",
        "sg_name": f"example-sg-{tag}",
        "vpc_id": f"vpc-example-{tag}",
        "subnet_id": f"subnet-example-{tag}",
        "ami_id": f"ami-example-{tag}",
        "snap_id": f"snap-example-{tag}",
        "bucket": f"example-bucket-{tag}",
        "key": f"logs/example-{tag}.json",
        "version_id": f"example-ver-{tag}",
        "mfa": f"MFA-EXAMPLE-{num} 000{num}",
        "fn_name": f"example-fn-{tag}",
        "qualifier": str(rng.randint(1, 25)),
        "db_id": f"example-db-{tag}",
        "db_snap_id": f"example-dbsnap-{tag}",
        "auto_db_snap_id": f"rds:example-db-{tag}-2026-12-01",
        "user_name": f"example-user-{tag}",
        "role_name": f"example-role-{tag}",
        "desc_sg": f"Example security group rules for {tag}",
        "desc_snap": f"Example EBS volume backup for {tag}",
        "desc_lam": f"Example Lambda release snapshot for {tag}",
        "limit_5_50": rng.randint(5, 50),
        "limit_20_100": rng.randint(20, 100),
        "limit_10_200": rng.randint(10, 200),
        "duration_mins": rng.choice([30, 60, 120, 180, 360, 720]),
        "ec2_state": rng.choice(["running", "stopped", "pending"]),
        "vol_state": rng.choice(["available", "in-use"]),
        "engine": rng.choice(["postgres", "mysql", "mariadb", "aurora-postgresql", "aurora-mysql"]),
        "master_region": rng.choice(["us-east-1", "eu-west-1", "us-west-2", "ap-northeast-1"]),
    }


def _build_scenarios_for_op(
    op_key: str,
    split: str,
    region: str,
    v: dict[str, Any],
) -> list[TemplateRow]:
    lim = v["limit_5_50"]
    lim20 = v["limit_20_100"]
    lim200 = v["limit_10_200"]

    if op_key == "ec2.DescribeInstances":
        return {
            "train": [
                ("ec2_di_tr_all_1", True, f"list my EC2 instances in {region}", {}, region, False, [], None),
                ("ec2_di_tr_all_2", False, f"what EC2 instances are in {region} right now?", {}, region, False, [], None),
                ("ec2_di_tr_id_1", True, f"check status of EC2 instance {v['instance_id']} in {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_di_tr_id_2", True, f"inspect compute instance {v['instance_id']} inside {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_di_tr_flt_1", True, f"show {v['ec2_state']} EC2 instances in {region}", {"Filters": [{"Name": "instance-state-name", "Values": [v["ec2_state"]]}]}, region, False, [], None),
                ("ec2_di_tr_max_1", True, f"get up to {lim} EC2 instances in {region}", {"MaxResults": lim}, region, False, [], None),
            ],
            "valid": [
                ("ec2_di_va_all_1", True, f"show all virtual servers in {region}", {}, region, False, [], None),
                ("ec2_di_va_all_2", False, f"which EC2 machines exist in {region}?", {}, region, False, [], None),
                ("ec2_di_va_id_1", True, f"describe instance {v['instance_id']} inside {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_di_va_max_1", True, f"fetch at most {lim} EC2 machines in {region}", {"MaxResults": lim}, region, False, [], None),
            ],
            "test": [
                ("ec2_di_te_all_1", True, f"display EC2 compute nodes for {region}", {}, region, False, [], None),
                ("ec2_di_te_id_1", True, f"look up EC2 node {v['instance_id']} in {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_di_te_flt_1", True, f"find {v['ec2_state']} EC2 instances in {region}", {"Filters": [{"Name": "instance-state-name", "Values": [v["ec2_state"]]}]}, region, False, [], None),
                ("ec2_di_te_max_1", True, f"retrieve up to {lim} EC2 instances for {region}", {"MaxResults": lim}, region, False, [], None),
            ],
        }[split]

    if op_key == "ec2.DescribeVolumes":
        return {
            "train": [
                ("ec2_dv_tr_all_1", True, f"list EBS volumes in {region}", {}, region, False, [], None),
                ("ec2_dv_tr_all_2", False, f"which EBS storage volumes are provisioned in {region}?", {}, region, False, [], None),
                ("ec2_dv_tr_id_1", True, f"show details for EBS volume {v['volume_id']} in {region}", {"VolumeIds": [v["volume_id"]]}, region, False, [], None),
                ("ec2_dv_tr_flt_1", True, f"find {v['vol_state']} EBS volumes in {region}", {"Filters": [{"Name": "status", "Values": [v["vol_state"]]}]}, region, False, [], None),
                ("ec2_dv_tr_max_1", True, f"fetch up to {lim} EBS disks in {region}", {"MaxResults": lim}, region, False, [], None),
            ],
            "valid": [
                ("ec2_dv_va_all_1", False, f"what EBS storage volumes exist in {region}?", {}, region, False, [], None),
                ("ec2_dv_va_all_2", True, f"display block volumes inside {region}", {}, region, False, [], None),
                ("ec2_dv_va_id_1", True, f"inspect volume {v['volume_id']} in {region}", {"VolumeIds": [v["volume_id"]]}, region, False, [], None),
                ("ec2_dv_va_max_1", True, f"return up to {lim} EBS volumes in {region}", {"MaxResults": lim}, region, False, [], None),
            ],
            "test": [
                ("ec2_dv_te_all_1", True, f"display my block storage volumes for {region}", {}, region, False, [], None),
                ("ec2_dv_te_id_1", True, f"look up EBS volume {v['volume_id']} in {region}", {"VolumeIds": [v["volume_id"]]}, region, False, [], None),
                ("ec2_dv_te_flt_1", True, f"list {v['vol_state']} block storage disks in {region}", {"Filters": [{"Name": "status", "Values": [v["vol_state"]]}]}, region, False, [], None),
            ],
        }[split]

    if op_key == "ec2.DescribeSecurityGroups":
        return {
            "train": [
                ("ec2_dsg_tr_all_1", True, f"list security groups in {region}", {}, region, False, [], None),
                ("ec2_dsg_tr_all_2", False, f"which security groups exist in {region}?", {}, region, False, [], None),
                ("ec2_dsg_tr_id_1", True, f"describe security group {v['sg_id']} in {region}", {"GroupIds": [v["sg_id"]]}, region, False, [], None),
                ("ec2_dsg_tr_nm_1", True, f"show default VPC security group named {v['sg_name']} in {region}", {"GroupNames": [v["sg_name"]]}, region, False, [], None),
                ("ec2_dsg_tr_max_1", True, f"list up to {lim} firewall groups in {region}", {"MaxResults": lim}, region, False, [], None),
            ],
            "valid": [
                ("ec2_dsg_va_all_1", True, f"show EC2 firewall groups in {region}", {}, region, False, [], None),
                ("ec2_dsg_va_id_1", True, f"inspect security group ID {v['sg_id']} in {region}", {"GroupIds": [v["sg_id"]]}, region, False, [], None),
                ("ec2_dsg_va_nm_1", True, f"check default-VPC security group {v['sg_name']} in {region}", {"GroupNames": [v["sg_name"]]}, region, False, [], None),
                ("ec2_dsg_va_max_1", True, f"fetch at most {lim} security groups in {region}", {"MaxResults": lim}, region, False, [], None),
            ],
            "test": [
                ("ec2_dsg_te_all_1", True, f"display all security groups for {region}", {}, region, False, [], None),
                ("ec2_dsg_te_id_1", True, f"get rules for security group {v['sg_id']} in {region}", {"GroupIds": [v["sg_id"]]}, region, False, [], None),
                ("ec2_dsg_te_nm_1", True, f"inspect default VPC firewall group {v['sg_name']} in {region}", {"GroupNames": [v["sg_name"]]}, region, False, [], None),
            ],
        }[split]

    if op_key == "ec2.DescribeVpcs":
        return {
            "train": [
                ("ec2_dvpc_tr_all_1", True, f"list VPCs in {region}", {}, region, False, [], None),
                ("ec2_dvpc_tr_all_2", False, f"which VPC networks are in {region}?", {}, region, False, [], None),
                ("ec2_dvpc_tr_id_1", True, f"show VPC {v['vpc_id']} in {region}", {"VpcIds": [v["vpc_id"]]}, region, False, [], None),
                ("ec2_dvpc_tr_flt_1", True, f"find available VPCs in {region}", {"Filters": [{"Name": "state", "Values": ["available"]}]}, region, False, [], None),
                ("ec2_dvpc_tr_max_1", True, f"fetch up to {lim} VPCs in {region}", {"MaxResults": lim}, region, False, [], None),
            ],
            "valid": [
                ("ec2_dvpc_va_all_1", False, f"what virtual private clouds are in {region}?", {}, region, False, [], None),
                ("ec2_dvpc_va_all_2", True, f"list virtual private networks in {region}", {}, region, False, [], None),
                ("ec2_dvpc_va_id_1", True, f"inspect VPC {v['vpc_id']} inside {region}", {"VpcIds": [v["vpc_id"]]}, region, False, [], None),
                ("ec2_dvpc_va_max_1", True, f"show up to {lim} VPC networks in {region}", {"MaxResults": lim}, region, False, [], None),
            ],
            "test": [
                ("ec2_dvpc_te_all_1", True, f"display my VPC networks in {region}", {}, region, False, [], None),
                ("ec2_dvpc_te_id_1", True, f"describe VPC ID {v['vpc_id']} for {region}", {"VpcIds": [v["vpc_id"]]}, region, False, [], None),
                ("ec2_dvpc_te_flt_1", True, f"check available virtual private clouds in {region}", {"Filters": [{"Name": "state", "Values": ["available"]}]}, region, False, [], None),
            ],
        }[split]

    if op_key == "ec2.DescribeSubnets":
        return {
            "train": [
                ("ec2_dsub_tr_all_1", True, f"list subnets in {region}", {}, region, False, [], None),
                ("ec2_dsub_tr_all_2", False, f"which VPC subnets are configured in {region}?", {}, region, False, [], None),
                ("ec2_dsub_tr_id_1", True, f"show subnet {v['subnet_id']} in {region}", {"SubnetIds": [v["subnet_id"]]}, region, False, [], None),
                ("ec2_dsub_tr_flt_1", True, f"list subnets inside VPC {v['vpc_id']} in {region}", {"Filters": [{"Name": "vpc-id", "Values": [v["vpc_id"]]}]}, region, False, [], None),
                ("ec2_dsub_tr_max_1", True, f"get up to {lim} subnets in {region}", {"MaxResults": lim}, region, False, [], None),
            ],
            "valid": [
                ("ec2_dsub_va_all_1", False, f"what VPC subnets exist in {region}?", {}, region, False, [], None),
                ("ec2_dsub_va_all_2", True, f"show VPC subnets in {region}", {}, region, False, [], None),
                ("ec2_dsub_va_id_1", True, f"inspect subnet {v['subnet_id']} in {region}", {"SubnetIds": [v["subnet_id"]]}, region, False, [], None),
                ("ec2_dsub_va_flt_1", True, f"find subnets belonging to VPC {v['vpc_id']} in {region}", {"Filters": [{"Name": "vpc-id", "Values": [v["vpc_id"]]}]}, region, False, [], None),
            ],
            "test": [
                ("ec2_dsub_te_all_1", True, f"display all subnets for {region}", {}, region, False, [], None),
                ("ec2_dsub_te_id_1", True, f"look up subnet ID {v['subnet_id']} in {region}", {"SubnetIds": [v["subnet_id"]]}, region, False, [], None),
                ("ec2_dsub_te_max_1", True, f"fetch at most {lim} subnets in {region}", {"MaxResults": lim}, region, False, [], None),
            ],
        }[split]

    if op_key == "ec2.DescribeImages":
        return {
            "train": [
                ("ec2_dimg_tr_own_1", True, f"list my owned AMIs in {region}", {"Owners": ["self"]}, region, False, [], None),
                ("ec2_dimg_tr_own_2", False, f"which machine images do I own in {region}?", {"Owners": ["self"]}, region, False, [], None),
                ("ec2_dimg_tr_id_1", True, f"describe AMI {v['ami_id']} in {region}", {"ImageIds": [v["ami_id"]]}, region, False, [], None),
                ("ec2_dimg_tr_amz_1", True, f"show up to {lim} Amazon-owned AMIs in {region}", {"Owners": ["amazon"], "MaxResults": lim}, region, False, [], None),
                ("ec2_dimg_tr_flt_1", True, f"find available AMIs owned by self in {region}", {"Owners": ["self"], "Filters": [{"Name": "state", "Values": ["available"]}]}, region, False, [], None),
            ],
            "valid": [
                ("ec2_dimg_va_own_1", True, f"show machine images owned by my account in {region}", {"Owners": ["self"]}, region, False, [], None),
                ("ec2_dimg_va_id_1", True, f"inspect image {v['ami_id']} in {region}", {"ImageIds": [v["ami_id"]]}, region, False, [], None),
                ("ec2_dimg_va_max_1", True, f"list up to {lim} AMIs owned by me in {region}", {"Owners": ["self"], "MaxResults": lim}, region, False, [], None),
            ],
            "test": [
                ("ec2_dimg_te_own_1", True, f"display AMIs I own for {region}", {"Owners": ["self"]}, region, False, [], None),
                ("ec2_dimg_te_id_1", True, f"look up AMI ID {v['ami_id']} in {region}", {"ImageIds": [v["ami_id"]]}, region, False, [], None),
                ("ec2_dimg_te_amz_1", True, f"fetch up to {lim} Amazon AMIs in {region}", {"Owners": ["amazon"], "MaxResults": lim}, region, False, [], None),
            ],
        }[split]

    if op_key == "ec2.DescribeSnapshots":
        return {
            "train": [
                ("ec2_dsnp_tr_own_1", True, f"list my EBS snapshots in {region}", {"OwnerIds": ["self"]}, region, False, [], None),
                ("ec2_dsnp_tr_own_2", False, f"which EBS volume snapshots do I own in {region}?", {"OwnerIds": ["self"]}, region, False, [], None),
                ("ec2_dsnp_tr_id_1", True, f"describe snapshot {v['snap_id']} in {region}", {"SnapshotIds": [v["snap_id"]]}, region, False, [], None),
                ("ec2_dsnp_tr_flt_1", True, f"find snapshots for volume {v['volume_id']} in {region}", {"Filters": [{"Name": "volume-id", "Values": [v["volume_id"]]}]}, region, False, [], None),
                ("ec2_dsnp_tr_max_1", True, f"list up to {lim} of my EBS snapshots in {region}", {"OwnerIds": ["self"], "MaxResults": lim}, region, False, [], None),
            ],
            "valid": [
                ("ec2_dsnp_va_own_1", True, f"show EBS backups owned by me in {region}", {"OwnerIds": ["self"]}, region, False, [], None),
                ("ec2_dsnp_va_id_1", True, f"inspect snapshot {v['snap_id']} inside {region}", {"SnapshotIds": [v["snap_id"]]}, region, False, [], None),
                ("ec2_dsnp_va_flt_1", True, f"check snapshots belonging to volume {v['volume_id']} in {region}", {"Filters": [{"Name": "volume-id", "Values": [v["volume_id"]]}]}, region, False, [], None),
            ],
            "test": [
                ("ec2_dsnp_te_own_1", True, f"display my own EBS snapshots for {region}", {"OwnerIds": ["self"]}, region, False, [], None),
                ("ec2_dsnp_te_id_1", True, f"look up snapshot ID {v['snap_id']} in {region}", {"SnapshotIds": [v["snap_id"]]}, region, False, [], None),
                ("ec2_dsnp_te_max_1", True, f"fetch up to {lim} self-owned EBS snapshots in {region}", {"OwnerIds": ["self"], "MaxResults": lim}, region, False, [], None),
            ],
        }[split]

    if op_key == "ec2.StartInstances":
        return {
            "train": [
                ("ec2_start_tr_1", True, f"start EC2 instance {v['instance_id']} in {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_start_tr_2", True, f"boot up server {v['instance_id']} in {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_start_tr_3", True, f"power on stopped EC2 node {v['instance_id']} in {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_start_tr_4", True, f"resume EC2 instance {v['instance_id']} in {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_start_tr_c1", True, f"start an EC2 instance in {region}", {}, region, True, ["InstanceIds"], "Which EC2 instance ID(s) do you want to start?"),
                ("ec2_start_tr_c2", True, f"boot up my stopped server in {region}", {}, region, True, ["InstanceIds"], "Which EC2 instance ID(s) do you want to start?"),
            ],
            "valid": [
                ("ec2_start_va_1", True, f"turn on instance {v['instance_id']} in {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_start_va_2", True, f"wake up EC2 server {v['instance_id']} in {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_start_va_c1", True, f"power on one of my EC2 servers in {region}", {}, region, True, ["InstanceIds"], "Please provide the EC2 instance ID(s) to start."),
            ],
            "test": [
                ("ec2_start_te_1", True, f"bring EC2 machine {v['instance_id']} online in {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_start_te_2", True, f"launch stopped EC2 instance {v['instance_id']} back up in {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_start_te_c1", True, f"boot up a stopped instance in {region}", {}, region, True, ["InstanceIds"], "Which instance ID(s) should be started?"),
            ],
        }[split]

    if op_key == "ec2.StopInstances":
        return {
            "train": [
                ("ec2_stop_tr_1", True, f"stop EC2 instance {v['instance_id']} in {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_stop_tr_2", True, f"shut down EC2 machine {v['instance_id']} in {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_stop_tr_3", True, f"hibernate EC2 instance {v['instance_id']} in {region}", {"InstanceIds": [v["instance_id"]], "Hibernate": True}, region, False, [], None),
                ("ec2_stop_tr_4", True, f"force stop stuck EC2 instance {v['instance_id']} in {region}", {"InstanceIds": [v["instance_id"]], "Force": True}, region, False, [], None),
                ("ec2_stop_tr_c1", True, f"stop an EC2 instance in {region}", {}, region, True, ["InstanceIds"], "Which EC2 instance ID(s) do you want to stop?"),
                ("ec2_stop_tr_c2", True, f"shut down a running server in {region}", {}, region, True, ["InstanceIds"], "Which EC2 instance ID(s) do you want to stop?"),
            ],
            "valid": [
                ("ec2_stop_va_1", True, f"pause EC2 server {v['instance_id']} in {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_stop_va_2", True, f"hibernate server {v['instance_id']} inside {region}", {"InstanceIds": [v["instance_id"]], "Hibernate": True}, region, False, [], None),
                ("ec2_stop_va_c1", True, f"turn off one of my servers in {region}", {}, region, True, ["InstanceIds"], "Please specify the EC2 instance ID(s) to stop."),
            ],
            "test": [
                ("ec2_stop_te_1", True, f"power off instance {v['instance_id']} in {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_stop_te_2", True, f"halt running EC2 node {v['instance_id']} in {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_stop_te_c1", True, f"halt a running EC2 machine in {region}", {}, region, True, ["InstanceIds"], "Which EC2 instance ID(s) would you like to stop?"),
            ],
        }[split]

    if op_key == "ec2.RebootInstances":
        return {
            "train": [
                ("ec2_reb_tr_1", True, f"reboot EC2 instance {v['instance_id']} in {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_reb_tr_2", True, f"restart EC2 server {v['instance_id']} in {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_reb_tr_3", True, f"send a reboot request for instance {v['instance_id']} in {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_reb_tr_c1", True, f"reboot an EC2 server in {region}", {}, region, True, ["InstanceIds"], "Which EC2 instance ID(s) do you want to reboot?"),
                ("ec2_reb_tr_c2", True, f"restart one of my virtual machines in {region}", {}, region, True, ["InstanceIds"], "Which EC2 instance ID(s) do you want to reboot?"),
            ],
            "valid": [
                ("ec2_reb_va_1", True, f"restart EC2 machine {v['instance_id']} in {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_reb_va_2", True, f"bounce EC2 node {v['instance_id']} inside {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_reb_va_c1", True, f"restart one of my EC2 instances in {region}", {}, region, True, ["InstanceIds"], "Please provide the EC2 instance ID(s) to reboot."),
            ],
            "test": [
                ("ec2_reb_te_1", True, f"cycle server {v['instance_id']} in {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_reb_te_2", True, f"reboot compute node {v['instance_id']} for {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_reb_te_c1", True, f"reboot a running machine in {region}", {}, region, True, ["InstanceIds"], "Which instance ID(s) should be rebooted?"),
            ],
        }[split]

    if op_key == "ec2.TerminateInstances":
        return {
            "train": [
                ("ec2_term_tr_1", True, f"terminate EC2 instance {v['instance_id']} in {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_term_tr_2", True, f"permanently tear down server {v['instance_id']} in {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_term_tr_3", True, f"destroy EC2 node {v['instance_id']} in {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_term_tr_c1", True, f"terminate an EC2 instance in {region}", {}, region, True, ["InstanceIds"], "Which EC2 instance ID(s) do you want to permanently terminate?"),
                ("ec2_term_tr_c2", True, f"permanently destroy a compute node in {region}", {}, region, True, ["InstanceIds"], "Which EC2 instance ID(s) do you want to permanently terminate?"),
            ],
            "valid": [
                ("ec2_term_va_1", True, f"permanently destroy EC2 server {v['instance_id']} in {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_term_va_2", True, f"decommission EC2 instance {v['instance_id']} in {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_term_va_c1", True, f"permanently delete an EC2 machine in {region}", {}, region, True, ["InstanceIds"], "Please provide the exact EC2 instance ID(s) to terminate."),
            ],
            "test": [
                ("ec2_term_te_1", True, f"delete EC2 instance {v['instance_id']} permanently in {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_term_te_2", True, f"shut down and remove EC2 node {v['instance_id']} in {region}", {"InstanceIds": [v["instance_id"]]}, region, False, [], None),
                ("ec2_term_te_c1", True, f"destroy one of my EC2 instances in {region}", {}, region, True, ["InstanceIds"], "Which EC2 instance ID(s) should be permanently terminated?"),
            ],
        }[split]

    if op_key == "ec2.CreateSecurityGroup":
        return {
            "train": [
                ("ec2_csg_tr_1", True, f"create security group {v['sg_name']} in VPC {v['vpc_id']} in {region} with description {v['desc_sg']}", {"GroupName": v["sg_name"], "VpcId": v["vpc_id"], "Description": v["desc_sg"]}, region, False, [], None),
                ("ec2_csg_tr_2", True, f"add firewall group {v['sg_name']} for VPC {v['vpc_id']} in {region} described as {v['desc_sg']}", {"GroupName": v["sg_name"], "VpcId": v["vpc_id"], "Description": v["desc_sg"]}, region, False, [], None),
                ("ec2_csg_tr_c1", True, f"create security group {v['sg_name']} in {region} with description {v['desc_sg']}", {"GroupName": v["sg_name"], "Description": v["desc_sg"]}, region, True, ["VpcId"], "Which VPC ID should this security group be created in?"),
                ("ec2_csg_tr_c2", True, f"create a new EC2 security group in {region}", {}, region, True, ["Description", "GroupName", "VpcId"], "Please provide the security group name, description, and VPC ID."),
            ],
            "valid": [
                ("ec2_csg_va_1", True, f"make firewall group {v['sg_name']} inside VPC {v['vpc_id']} in {region} described as {v['desc_sg']}", {"GroupName": v["sg_name"], "VpcId": v["vpc_id"], "Description": v["desc_sg"]}, region, False, [], None),
                ("ec2_csg_va_c1", True, f"set up security group {v['sg_name']} described as {v['desc_sg']} in {region}", {"GroupName": v["sg_name"], "Description": v["desc_sg"]}, region, True, ["VpcId"], "Please specify the VPC ID for the new security group."),
                ("ec2_csg_va_c2", True, f"build a new firewall group in {region}", {}, region, True, ["Description", "GroupName", "VpcId"], "Please provide the security group name, description, and VPC ID."),
            ],
            "test": [
                ("ec2_csg_te_1", True, f"provision EC2 security group {v['sg_name']} for VPC {v['vpc_id']} in {region} with description {v['desc_sg']}", {"GroupName": v["sg_name"], "VpcId": v["vpc_id"], "Description": v["desc_sg"]}, region, False, [], None),
                ("ec2_csg_te_c1", True, f"add security group {v['sg_name']} in {region} with description {v['desc_sg']}", {"GroupName": v["sg_name"], "Description": v["desc_sg"]}, region, True, ["VpcId"], "Which VPC ID should contain this security group?"),
                ("ec2_csg_te_c2", True, f"create a firewall group inside VPC {v['vpc_id']} in {region}", {"VpcId": v["vpc_id"]}, region, True, ["Description", "GroupName"], "What security group name and description do you want to use?"),
            ],
        }[split]

    if op_key == "ec2.CreateSnapshot":
        return {
            "train": [
                ("ec2_csnap_tr_1", True, f"create snapshot of EBS volume {v['volume_id']} in {region}", {"VolumeId": v["volume_id"]}, region, False, [], None),
                ("ec2_csnap_tr_2", True, f"back up volume {v['volume_id']} in {region} with description {v['desc_snap']}", {"VolumeId": v["volume_id"], "Description": v["desc_snap"]}, region, False, [], None),
                ("ec2_csnap_tr_3", True, f"make a snapshot backup for EBS disk {v['volume_id']} in {region}", {"VolumeId": v["volume_id"]}, region, False, [], None),
                ("ec2_csnap_tr_c1", True, f"create an EBS snapshot in {region}", {}, region, True, ["VolumeId"], "Which EBS volume ID do you want to snapshot?"),
                ("ec2_csnap_tr_c2", True, f"back up one of my EBS volumes in {region}", {}, region, True, ["VolumeId"], "Which EBS volume ID do you want to snapshot?"),
            ],
            "valid": [
                ("ec2_csnap_va_1", True, f"take a snapshot of volume {v['volume_id']} inside {region}", {"VolumeId": v["volume_id"]}, region, False, [], None),
                ("ec2_csnap_va_2", True, f"snapshot volume {v['volume_id']} in {region} described as {v['desc_snap']}", {"VolumeId": v["volume_id"], "Description": v["desc_snap"]}, region, False, [], None),
                ("ec2_csnap_va_c1", True, f"snap a backup of one of my EBS volumes in {region}", {}, region, True, ["VolumeId"], "Please provide the EBS volume ID to snapshot."),
            ],
            "test": [
                ("ec2_csnap_te_1", True, f"snapshot EBS disk {v['volume_id']} for {region}", {"VolumeId": v["volume_id"]}, region, False, [], None),
                ("ec2_csnap_te_2", True, f"archive EBS volume {v['volume_id']} in {region} with description {v['desc_snap']}", {"VolumeId": v["volume_id"], "Description": v["desc_snap"]}, region, False, [], None),
                ("ec2_csnap_te_c1", True, f"make a volume backup snapshot in {region}", {}, region, True, ["VolumeId"], "Which volume ID should be snapshotted?"),
            ],
        }[split]

    if op_key == "ec2.DeleteSnapshot":
        return {
            "train": [
                ("ec2_dsnap_tr_1", True, f"delete EBS snapshot {v['snap_id']} in {region}", {"SnapshotId": v["snap_id"]}, region, False, [], None),
                ("ec2_dsnap_tr_2", True, f"remove volume backup snapshot {v['snap_id']} in {region}", {"SnapshotId": v["snap_id"]}, region, False, [], None),
                ("ec2_dsnap_tr_3", True, f"permanently discard snapshot {v['snap_id']} in {region}", {"SnapshotId": v["snap_id"]}, region, False, [], None),
                ("ec2_dsnap_tr_c1", True, f"delete an EBS snapshot in {region}", {}, region, True, ["SnapshotId"], "Which EBS snapshot ID do you want to permanently delete?"),
                ("ec2_dsnap_tr_c2", True, f"remove an old EBS backup in {region}", {}, region, True, ["SnapshotId"], "Which EBS snapshot ID do you want to permanently delete?"),
            ],
            "valid": [
                ("ec2_dsnap_va_1", True, f"permanently remove snapshot {v['snap_id']} in {region}", {"SnapshotId": v["snap_id"]}, region, False, [], None),
                ("ec2_dsnap_va_2", True, f"clean up EBS snapshot {v['snap_id']} in {region}", {"SnapshotId": v["snap_id"]}, region, False, [], None),
                ("ec2_dsnap_va_c1", True, f"erase an old volume snapshot in {region}", {}, region, True, ["SnapshotId"], "Please specify the exact snapshot ID to delete."),
            ],
            "test": [
                ("ec2_dsnap_te_1", True, f"erase EBS snapshot {v['snap_id']} for {region}", {"SnapshotId": v["snap_id"]}, region, False, [], None),
                ("ec2_dsnap_te_2", True, f"purge snapshot {v['snap_id']} in {region}", {"SnapshotId": v["snap_id"]}, region, False, [], None),
                ("ec2_dsnap_te_c1", True, f"remove a snapshot permanently in {region}", {}, region, True, ["SnapshotId"], "Which snapshot ID do you want to delete?"),
            ],
        }[split]

    if op_key == "ec2.DeleteSecurityGroup":
        return {
            "train": [
                ("ec2_delsg_tr_id_1", True, f"delete security group {v['sg_id']} in {region}", {"GroupId": v["sg_id"]}, region, False, [], None),
                ("ec2_delsg_tr_id_2", True, f"remove EC2 firewall group ID {v['sg_id']} in {region}", {"GroupId": v["sg_id"]}, region, False, [], None),
                ("ec2_delsg_tr_nm_1", True, f"delete default VPC security group named {v['sg_name']} in {region}", {"GroupName": v["sg_name"]}, region, False, [], None),
                ("ec2_delsg_tr_nm_2", True, f"remove default VPC firewall {v['sg_name']} in {region}", {"GroupName": v["sg_name"]}, region, False, [], None),
                ("ec2_delsg_tr_c1", True, f"delete an EC2 security group in {region}", {}, region, True, ["GroupId", "GroupName"], "Which security group ID (or default-VPC group name) do you want to delete?"),
            ],
            "valid": [
                ("ec2_delsg_va_id_1", True, f"remove security group ID {v['sg_id']} inside {region}", {"GroupId": v["sg_id"]}, region, False, [], None),
                ("ec2_delsg_va_nm_1", True, f"remove default-VPC security group {v['sg_name']} in {region}", {"GroupName": v["sg_name"]}, region, False, [], None),
                ("ec2_delsg_va_c1", True, f"delete a firewall group in {region}", {}, region, True, ["GroupId", "GroupName"], "Please provide the security group ID (or name if in the default VPC) to delete."),
            ],
            "test": [
                ("ec2_delsg_te_id_1", True, f"erase security group {v['sg_id']} for {region}", {"GroupId": v["sg_id"]}, region, False, [], None),
                ("ec2_delsg_te_nm_1", True, f"erase default VPC security group {v['sg_name']} in {region}", {"GroupName": v["sg_name"]}, region, False, [], None),
                ("ec2_delsg_te_c1", True, f"get rid of one of my security groups in {region}", {}, region, True, ["GroupId", "GroupName"], "Which security group ID (or default-VPC name) should be deleted?"),
            ],
        }[split]

    # ---------------- S3 ----------------
    if op_key == "s3.ListBuckets":
        return {
            "train": [
                ("s3_lb_tr_gl_1", True, "list all my S3 buckets", {}, None, False, [], None),
                ("s3_lb_tr_gl_2", False, "which S3 buckets exist in my AWS account?", {}, None, False, [], None),
                ("s3_lb_tr_pf_1", True, f"list S3 buckets starting with prefix example-{v['tag']}", {"Prefix": f"example-{v['tag']}"}, None, False, [], None),
                ("s3_lb_tr_max_1", True, f"show up to {lim200} of my S3 buckets", {"MaxBuckets": lim200}, None, False, [], None),
                ("s3_lb_tr_rg_1", True, f"list S3 buckets located in region {region}", {"BucketRegion": region}, region, False, [], None),
                ("s3_lb_tr_rg_2", True, f"fetch up to {lim200} S3 buckets in region {region}", {"BucketRegion": region, "MaxBuckets": lim200}, region, False, [], None),
            ],
            "valid": [
                ("s3_lb_va_gl_1", True, "show every S3 storage bucket in my account", {}, None, False, [], None),
                ("s3_lb_va_pf_1", True, f"find S3 buckets with prefix example-{v['tag']}", {"Prefix": f"example-{v['tag']}"}, None, False, [], None),
                ("s3_lb_va_rg_1", True, f"filter my S3 buckets to region {region} with a limit of {lim200}", {"BucketRegion": region, "MaxBuckets": lim200}, region, False, [], None),
                ("s3_lb_va_rg_2", True, f"list S3 buckets stored in {region}", {"BucketRegion": region}, region, False, [], None),
            ],
            "test": [
                ("s3_lb_te_gl_1", True, "display all general-purpose S3 buckets I own", {}, None, False, [], None),
                ("s3_lb_te_pf_1", True, f"look up S3 buckets beginning with example-{v['tag']}", {"Prefix": f"example-{v['tag']}"}, None, False, [], None),
                ("s3_lb_te_rg_1", True, f"show S3 buckets stored specifically in {region}", {"BucketRegion": region}, region, False, [], None),
                ("s3_lb_te_max_1", True, f"list up to {lim200} buckets across my account", {"MaxBuckets": lim200}, None, False, [], None),
            ],
        }[split]

    if op_key == "s3.ListObjectsV2":
        return {
            "train": [
                ("s3_lo_tr_1", True, f"list objects in S3 bucket {v['bucket']} in {region}", {"Bucket": v["bucket"]}, region, False, [], None),
                ("s3_lo_tr_2", True, f"list files under prefix logs/ in bucket {v['bucket']} in {region}", {"Bucket": v["bucket"], "Prefix": "logs/"}, region, False, [], None),
                ("s3_lo_tr_3", True, f"list up to {lim200} files under prefix logs/ in bucket {v['bucket']} in {region}", {"Bucket": v["bucket"], "Prefix": "logs/", "MaxKeys": lim200}, region, False, [], None),
                ("s3_lo_tr_4", True, f"show up to {lim200} objects in bucket {v['bucket']} in {region}", {"Bucket": v["bucket"], "MaxKeys": lim200}, region, False, [], None),
                ("s3_lo_tr_c1", True, f"list objects in an S3 bucket in {region}", {}, region, True, ["Bucket"], "Which S3 bucket name do you want to list objects from?"),
            ],
            "valid": [
                ("s3_lo_va_1", True, f"show stored keys inside bucket {v['bucket']} in {region}", {"Bucket": v["bucket"]}, region, False, [], None),
                ("s3_lo_va_2", True, f"fetch up to {lim200} keys inside bucket {v['bucket']} in {region}", {"Bucket": v["bucket"], "MaxKeys": lim200}, region, False, [], None),
                ("s3_lo_va_c1", True, f"show files inside one of my buckets in {region}", {}, region, True, ["Bucket"], "Please provide the S3 bucket name."),
            ],
            "test": [
                ("s3_lo_te_1", True, f"display contents of S3 bucket {v['bucket']} for {region}", {"Bucket": v["bucket"]}, region, False, [], None),
                ("s3_lo_te_2", True, f"list up to {lim200} objects with prefix logs/ in {v['bucket']} for {region}", {"Bucket": v["bucket"], "Prefix": "logs/", "MaxKeys": lim200}, region, False, [], None),
                ("s3_lo_te_c1", True, f"browse objects in an S3 bucket in {region}", {}, region, True, ["Bucket"], "Which bucket name would you like to inspect?"),
            ],
        }[split]

    if op_key == "s3.HeadBucket":
        return {
            "train": [
                ("s3_hb_tr_1", True, f"check if S3 bucket {v['bucket']} exists and is accessible in {region}", {"Bucket": v["bucket"]}, region, False, [], None),
                ("s3_hb_tr_2", True, f"find which AWS region S3 bucket {v['bucket']} resides in via {region}", {"Bucket": v["bucket"]}, region, False, [], None),
                ("s3_hb_tr_3", True, f"verify bucket {v['bucket']} availability from {region}", {"Bucket": v["bucket"]}, region, False, [], None),
                ("s3_hb_tr_c1", True, f"check whether an S3 bucket is accessible in {region}", {}, region, True, ["Bucket"], "Which S3 bucket name do you want to check?"),
                ("s3_hb_tr_c2", True, f"find out which region an S3 bucket is stored in via {region}", {}, region, True, ["Bucket"], "Which S3 bucket name do you want to check?"),
            ],
            "valid": [
                ("s3_hb_va_1", True, f"verify access to S3 bucket {v['bucket']} in {region}", {"Bucket": v["bucket"]}, region, False, [], None),
                ("s3_hb_va_2", True, f"determine the region of bucket {v['bucket']} using {region}", {"Bucket": v["bucket"]}, region, False, [], None),
                ("s3_hb_va_c1", True, f"verify if one of my buckets exists in {region}", {}, region, True, ["Bucket"], "Please specify the S3 bucket name."),
            ],
            "test": [
                ("s3_hb_te_1", True, f"check accessibility of bucket {v['bucket']} for {region}", {"Bucket": v["bucket"]}, region, False, [], None),
                ("s3_hb_te_2", True, f"discover which region bucket {v['bucket']} belongs to via {region}", {"Bucket": v["bucket"]}, region, False, [], None),
                ("s3_hb_te_c1", True, f"confirm bucket accessibility in {region}", {}, region, True, ["Bucket"], "Which bucket name should be checked?"),
            ],
        }[split]

    if op_key == "s3.GetBucketLocation":
        return {
            "train": [
                ("s3_gbl_tr_1", True, f"run GetBucketLocation for S3 bucket {v['bucket']} via {region}", {"Bucket": v["bucket"]}, region, False, [], None),
                ("s3_gbl_tr_2", True, f"fetch legacy LocationConstraint for bucket {v['bucket']} using {region} endpoint", {"Bucket": v["bucket"]}, region, False, [], None),
                ("s3_gbl_tr_3", True, f"query the LocationConstraint tag of S3 bucket {v['bucket']} via {region}", {"Bucket": v["bucket"]}, region, False, [], None),
                ("s3_gbl_tr_c1", True, f"run legacy GetBucketLocation for an S3 bucket via {region}", {}, region, True, ["Bucket"], "Which S3 bucket name should GetBucketLocation query?"),
            ],
            "valid": [
                ("s3_gbl_va_1", True, f"retrieve legacy LocationConstraint XML for bucket {v['bucket']} via {region}", {"Bucket": v["bucket"]}, region, False, [], None),
                ("s3_gbl_va_2", True, f"call GetBucketLocation on S3 bucket {v['bucket']} using {region}", {"Bucket": v["bucket"]}, region, False, [], None),
                ("s3_gbl_va_c1", True, f"check legacy LocationConstraint of an S3 bucket via {region}", {}, region, True, ["Bucket"], "Please specify the S3 bucket name for GetBucketLocation."),
            ],
            "test": [
                ("s3_gbl_te_1", True, f"look up legacy LocationConstraint for {v['bucket']} via {region}", {"Bucket": v["bucket"]}, region, False, [], None),
                ("s3_gbl_te_2", True, f"query GetBucketLocation on bucket {v['bucket']} from {region} endpoint", {"Bucket": v["bucket"]}, region, False, [], None),
                ("s3_gbl_te_c1", True, f"get the LocationConstraint of an S3 bucket via {region}", {}, region, True, ["Bucket"], "Which bucket name should GetBucketLocation use?"),
            ],
        }[split]

    if op_key in (
        "s3.GetBucketVersioning",
        "s3.GetBucketEncryption",
        "s3.GetPublicAccessBlock",
        "s3.GetBucketPolicy",
        "s3.DeleteBucket",
    ):
        phrases = {
            "s3.GetBucketVersioning": (
                [
                    f"check versioning status on S3 bucket {v['bucket']} in {region}",
                    f"show versioning and MFA delete settings for bucket {v['bucket']} in {region}",
                    f"get versioning configuration for S3 bucket {v['bucket']} in {region}",
                ],
                [
                    f"inspect whether bucket {v['bucket']} has versioning enabled in {region}",
                    f"verify S3 versioning state on {v['bucket']} in {region}",
                ],
                [
                    f"show versioning configuration for {v['bucket']} in {region}",
                    f"check if versioning is active on S3 bucket {v['bucket']} for {region}",
                ],
                [f"check versioning on an S3 bucket in {region}", f"check whether bucket versioning is enabled in {region}"],
                [f"see if versioning is turned on for a bucket in {region}"],
                [f"inspect versioning state of a bucket in {region}"],
            ),
            "s3.GetBucketEncryption": (
                [
                    f"check default encryption settings on S3 bucket {v['bucket']} in {region}",
                    f"show SSE encryption rules for bucket {v['bucket']} in {region}",
                    f"inspect server-side encryption on {v['bucket']} in {region}",
                ],
                [
                    f"show server-side encryption configuration for {v['bucket']} in {region}",
                    f"verify default encryption on bucket {v['bucket']} in {region}",
                ],
                [
                    f"inspect encryption config of bucket {v['bucket']} in {region}",
                    f"read default encryption configuration for {v['bucket']} for {region}",
                ],
                [f"check encryption settings on an S3 bucket in {region}", f"inspect bucket encryption rules in {region}"],
                [f"see how one of my buckets is encrypted in {region}"],
                [f"inspect default bucket encryption in {region}"],
            ),
            "s3.GetPublicAccessBlock": (
                [
                    f"check public access block settings on S3 bucket {v['bucket']} in {region}",
                    f"inspect PublicAccessBlock rules for bucket {v['bucket']} in {region}",
                    f"get block public access configuration of {v['bucket']} in {region}",
                ],
                [
                    f"show bucket-level PublicAccessBlock for {v['bucket']} in {region}",
                    f"verify public access block config on {v['bucket']} in {region}",
                ],
                [
                    f"inspect block public access rules on {v['bucket']} in {region}",
                    f"read PublicAccessBlock settings of {v['bucket']} for {region}",
                ],
                [f"check public access block on an S3 bucket in {region}", f"inspect bucket PublicAccessBlock settings in {region}"],
                [f"see if public access is blocked on a bucket in {region}"],
                [f"inspect public access block config in {region}"],
            ),
            "s3.GetBucketPolicy": (
                [
                    f"show bucket policy attached to S3 bucket {v['bucket']} in {region}",
                    f"read resource policy of bucket {v['bucket']} in {region}",
                    f"get S3 access policy for {v['bucket']} in {region}",
                ],
                [
                    f"read access policy JSON for bucket {v['bucket']} in {region}",
                    f"inspect bucket policy attached to {v['bucket']} in {region}",
                ],
                [
                    f"fetch the resource policy of bucket {v['bucket']} in {region}",
                    f"display S3 bucket policy for {v['bucket']} in {region}",
                ],
                [f"read the policy of an S3 bucket in {region}", f"get a bucket's access policy in {region}"],
                [f"inspect the access policy on one of my buckets in {region}"],
                [f"retrieve a bucket policy in {region}"],
            ),
            "s3.DeleteBucket": (
                [
                    f"delete empty S3 bucket {v['bucket']} in {region}",
                    f"permanently delete S3 bucket {v['bucket']} in {region}",
                    f"remove empty bucket {v['bucket']} in {region}",
                ],
                [
                    f"permanently remove empty bucket {v['bucket']} in {region}",
                    f"delete S3 storage bucket {v['bucket']} inside {region}",
                ],
                [
                    f"erase empty S3 bucket {v['bucket']} for {region}",
                    f"destroy S3 bucket {v['bucket']} in {region}",
                ],
                [f"delete an S3 bucket in {region}", f"permanently remove an empty bucket in {region}"],
                [f"remove one of my empty buckets in {region}"],
                [f"permanently erase a bucket in {region}"],
            ),
        }[op_key]
        short = op_key.split(".")[1].lower()
        tr_ok, va_ok, te_ok, tr_cl, va_cl, te_cl = phrases
        rows: list[TemplateRow] = []
        if split == "train":
            for i, p in enumerate(tr_ok, 1):
                rows.append((f"s3_{short}_tr_{i}", True, p, {"Bucket": v["bucket"]}, region, False, [], None))
            for i, p in enumerate(tr_cl, 1):
                rows.append((f"s3_{short}_tr_c{i}", True, p, {}, region, True, ["Bucket"], "Which S3 bucket name do you want to use?"))
        elif split == "valid":
            for i, p in enumerate(va_ok, 1):
                rows.append((f"s3_{short}_va_{i}", True, p, {"Bucket": v["bucket"]}, region, False, [], None))
            for i, p in enumerate(va_cl, 1):
                rows.append((f"s3_{short}_va_c{i}", True, p, {}, region, True, ["Bucket"], "Please specify the S3 bucket name."))
        else:
            for i, p in enumerate(te_ok, 1):
                rows.append((f"s3_{short}_te_{i}", True, p, {"Bucket": v["bucket"]}, region, False, [], None))
            for i, p in enumerate(te_cl, 1):
                rows.append((f"s3_{short}_te_c{i}", True, p, {}, region, True, ["Bucket"], "Which bucket name should be used?"))
        return rows

    if op_key == "s3.DeleteObject":
        return {
            "train": [
                ("s3_do_tr_1", True, f"delete object {v['key']} from S3 bucket {v['bucket']} in {region}", {"Bucket": v["bucket"], "Key": v["key"]}, region, False, [], None),
                ("s3_do_tr_2", True, f"remove file {v['key']} from bucket {v['bucket']} in {region}", {"Bucket": v["bucket"], "Key": v["key"]}, region, False, [], None),
                ("s3_do_tr_ver", True, f"permanently delete version {v['version_id']} of {v['key']} in bucket {v['bucket']} in {region}", {"Bucket": v["bucket"], "Key": v["key"], "VersionId": v["version_id"]}, region, False, [], None),
                ("s3_do_tr_mfa", True, f"delete version {v['version_id']} of {v['key']} in MFA-enabled bucket {v['bucket']} in {region} using MFA {v['mfa']}", {"Bucket": v["bucket"], "Key": v["key"], "VersionId": v["version_id"], "MFA": v["mfa"]}, region, False, [], None),
                ("s3_do_tr_c1", True, f"delete object {v['key']} from an S3 bucket in {region}", {"Key": v["key"]}, region, True, ["Bucket"], "Which S3 bucket contains this object?"),
            ],
            "valid": [
                ("s3_do_va_1", True, f"remove key {v['key']} inside S3 bucket {v['bucket']} in {region}", {"Bucket": v["bucket"], "Key": v["key"]}, region, False, [], None),
                ("s3_do_va_ver", True, f"erase object version {v['version_id']} for key {v['key']} in {v['bucket']} in {region}", {"Bucket": v["bucket"], "Key": v["key"], "VersionId": v["version_id"]}, region, False, [], None),
                ("s3_do_va_c1", True, f"delete a file from S3 bucket {v['bucket']} in {region}", {"Bucket": v["bucket"]}, region, True, ["Key"], "Which object key do you want to delete?"),
            ],
            "test": [
                ("s3_do_te_1", True, f"erase object {v['key']} from bucket {v['bucket']} for {region}", {"Bucket": v["bucket"], "Key": v["key"]}, region, False, [], None),
                ("s3_do_te_ver", True, f"permanently remove version {v['version_id']} of object {v['key']} in {v['bucket']} in {region}", {"Bucket": v["bucket"], "Key": v["key"], "VersionId": v["version_id"]}, region, False, [], None),
                ("s3_do_te_c1", True, f"delete an S3 object in {region}", {}, region, True, ["Bucket", "Key"], "Please provide both the bucket name and object key to delete."),
            ],
        }[split]

    # ---------------- LAMBDA ----------------
    if op_key == "lambda.ListFunctions":
        mr = v["master_region"]
        return {
            "train": [
                ("lam_lf_tr_1", True, f"list Lambda functions in {region}", {}, region, False, [], None),
                ("lam_lf_tr_2", False, f"which Lambda functions are deployed in {region}?", {}, region, False, [], None),
                ("lam_lf_tr_3", True, f"show up to {lim} Lambda functions in {region}", {"MaxItems": lim}, region, False, [], None),
                ("lam_lf_tr_4", True, f"list all published versions of Lambda functions in {region}", {"FunctionVersion": "ALL"}, region, False, [], None),
                ("lam_lf_tr_mr", True, f"list all Lambda@Edge functions mastered in {mr} from {region}", {"MasterRegion": mr, "FunctionVersion": "ALL"}, region, False, [], None),
            ],
            "valid": [
                ("lam_lf_va_1", True, f"show my serverless functions in {region}", {}, region, False, [], None),
                ("lam_lf_va_2", True, f"return up to {lim} serverless functions in {region}", {"MaxItems": lim}, region, False, [], None),
                ("lam_lf_va_mr", True, f"find replicated Lambda functions with master region {mr} in {region}", {"MasterRegion": mr, "FunctionVersion": "ALL"}, region, False, [], None),
            ],
            "test": [
                ("lam_lf_te_1", True, f"display all Lambda functions deployed in {region}", {}, region, False, [], None),
                ("lam_lf_te_2", True, f"fetch up to {lim} functions in {region}", {"MaxItems": lim}, region, False, [], None),
                ("lam_lf_te_mr", True, f"inspect Lambda@Edge functions whose master region is {mr} from {region}", {"MasterRegion": mr, "FunctionVersion": "ALL"}, region, False, [], None),
            ],
        }[split]

    if op_key in ("lambda.GetFunction", "lambda.GetFunctionConfiguration"):
        is_cfg = op_key == "lambda.GetFunctionConfiguration"
        p = "lam_gfc" if is_cfg else "lam_gf"
        noun = "configuration" if is_cfg else "details"
        return {
            "train": [
                (f"{p}_tr_1", True, f"show Lambda {noun} for {v['fn_name']} in {region}", {"FunctionName": v["fn_name"]}, region, False, [], None),
                (f"{p}_tr_2", True, f"fetch Lambda {noun} of {v['fn_name']} in {region}", {"FunctionName": v["fn_name"]}, region, False, [], None),
                (f"{p}_tr_3", True, f"get {'settings' if is_cfg else 'details'} for Lambda {v['fn_name']} version {v['qualifier']} in {region}", {"FunctionName": v["fn_name"], "Qualifier": v["qualifier"]}, region, False, [], None),
                (f"{p}_tr_c1", True, f"show a Lambda function's {'settings' if is_cfg else 'details'} in {region}", {}, region, True, ["FunctionName"], "Which Lambda function name do you want to inspect?"),
            ],
            "valid": [
                (f"{p}_va_1", True, f"inspect {'config of' if is_cfg else 'function'} {v['fn_name']} inside {region}", {"FunctionName": v["fn_name"]}, region, False, [], None),
                (f"{p}_va_2", True, f"read {'runtime settings' if is_cfg else 'metadata'} for Lambda {v['fn_name']} version {v['qualifier']} in {region}", {"FunctionName": v["fn_name"], "Qualifier": v["qualifier"]}, region, False, [], None),
                (f"{p}_va_c1", True, f"check one of my Lambda functions' {'configurations' if is_cfg else 'info'} in {region}", {}, region, True, ["FunctionName"], "Please provide the Lambda function name."),
            ],
            "test": [
                (f"{p}_te_1", True, f"describe Lambda {noun} {v['fn_name']} for {region}", {"FunctionName": v["fn_name"]}, region, False, [], None),
                (f"{p}_te_2", True, f"look up {'configuration' if is_cfg else 'function package details'} for {v['fn_name']} version {v['qualifier']} in {region}", {"FunctionName": v["fn_name"], "Qualifier": v["qualifier"]}, region, False, [], None),
                (f"{p}_te_c1", True, f"retrieve {'settings' if is_cfg else 'details'} for a serverless function in {region}", {}, region, True, ["FunctionName"], "Which function name should be queried?"),
            ],
        }[split]

    if op_key == "lambda.ListVersionsByFunction":
        return {
            "train": [
                ("lam_lv_tr_1", True, f"list published versions of Lambda {v['fn_name']} in {region}", {"FunctionName": v["fn_name"]}, region, False, [], None),
                ("lam_lv_tr_2", True, f"get version history for function {v['fn_name']} in {region}", {"FunctionName": v["fn_name"]}, region, False, [], None),
                ("lam_lv_tr_3", True, f"list up to {lim} versions of Lambda {v['fn_name']} in {region}", {"FunctionName": v["fn_name"], "MaxItems": lim}, region, False, [], None),
                ("lam_lv_tr_c1", True, f"list versions of a Lambda function in {region}", {}, region, True, ["FunctionName"], "Which Lambda function name do you want to list versions for?"),
            ],
            "valid": [
                ("lam_lv_va_1", True, f"show up to {lim} versions for function {v['fn_name']} in {region}", {"FunctionName": v["fn_name"], "MaxItems": lim}, region, False, [], None),
                ("lam_lv_va_2", True, f"inspect published versions of {v['fn_name']} inside {region}", {"FunctionName": v["fn_name"]}, region, False, [], None),
                ("lam_lv_va_c1", True, f"check published versions of a function in {region}", {}, region, True, ["FunctionName"], "Please provide the Lambda function name."),
            ],
            "test": [
                ("lam_lv_te_1", True, f"display all versions of {v['fn_name']} in {region}", {"FunctionName": v["fn_name"]}, region, False, [], None),
                ("lam_lv_te_2", True, f"fetch up to {lim} published versions for {v['fn_name']} in {region}", {"FunctionName": v["fn_name"], "MaxItems": lim}, region, False, [], None),
                ("lam_lv_te_c1", True, f"fetch Lambda version history in {region}", {}, region, True, ["FunctionName"], "Which function name should I list versions for?"),
            ],
        }[split]

    if op_key == "lambda.ListAliases":
        return {
            "train": [
                ("lam_la_tr_1", True, f"list aliases for Lambda {v['fn_name']} in {region}", {"FunctionName": v["fn_name"]}, region, False, [], None),
                ("lam_la_tr_2", True, f"show aliases pointing to version {v['qualifier']} of Lambda {v['fn_name']} in {region}", {"FunctionName": v["fn_name"], "FunctionVersion": v["qualifier"]}, region, False, [], None),
                ("lam_la_tr_3", True, f"fetch up to {lim} aliases on function {v['fn_name']} in {region}", {"FunctionName": v["fn_name"], "MaxItems": lim}, region, False, [], None),
                ("lam_la_tr_c1", True, f"list aliases of a Lambda function in {region}", {}, region, True, ["FunctionName"], "Which Lambda function name do you want to list aliases for?"),
            ],
            "valid": [
                ("lam_la_va_1", True, f"show aliases pointing to versions of {v['fn_name']} in {region}", {"FunctionName": v["fn_name"]}, region, False, [], None),
                ("lam_la_va_2", True, f"list up to {lim} aliases for {v['fn_name']} in {region}", {"FunctionName": v["fn_name"], "MaxItems": lim}, region, False, [], None),
                ("lam_la_va_c1", True, f"inspect Lambda aliases in {region}", {}, region, True, ["FunctionName"], "Please provide the Lambda function name."),
            ],
            "test": [
                ("lam_la_te_1", True, f"display aliases on function {v['fn_name']} in {region}", {"FunctionName": v["fn_name"]}, region, False, [], None),
                ("lam_la_te_2", True, f"find aliases targeting version {v['qualifier']} of {v['fn_name']} in {region}", {"FunctionName": v["fn_name"], "FunctionVersion": v["qualifier"]}, region, False, [], None),
                ("lam_la_te_c1", True, f"check aliases for a serverless function in {region}", {}, region, True, ["FunctionName"], "Which function name do you want to check aliases for?"),
            ],
        }[split]

    if op_key == "lambda.ListEventSourceMappings":
        arn = f"arn:aws:sqs:{region}:000000000000:example-queue-{v['tag']}"
        return {
            "train": [
                ("lam_lesm_tr_1", True, f"list Lambda event source mappings in {region}", {}, region, False, [], None),
                ("lam_lesm_tr_2", True, f"show triggers connected to Lambda {v['fn_name']} in {region}", {"FunctionName": v["fn_name"]}, region, False, [], None),
                ("lam_lesm_tr_3", True, f"list mappings from event source {arn} in {region}", {"EventSourceArn": arn}, region, False, [], None),
                ("lam_lesm_tr_4", True, f"fetch up to {lim20} event source mappings in {region}", {"MaxItems": lim20}, region, False, [], None),
            ],
            "valid": [
                ("lam_lesm_va_1", True, f"inspect event source mappings for source {arn} in {region}", {"EventSourceArn": arn}, region, False, [], None),
                ("lam_lesm_va_2", True, f"list up to {lim20} Lambda triggers in {region}", {"MaxItems": lim20}, region, False, [], None),
                ("lam_lesm_va_3", True, f"check triggers wired to {v['fn_name']} in {region}", {"FunctionName": v["fn_name"]}, region, False, [], None),
            ],
            "test": [
                ("lam_lesm_te_1", True, f"display all Lambda event triggers for {region}", {}, region, False, [], None),
                ("lam_lesm_te_2", True, f"look up triggers attached to {v['fn_name']} in {region}", {"FunctionName": v["fn_name"]}, region, False, [], None),
                ("lam_lesm_te_3", True, f"show Lambda triggers for source {arn} in {region}", {"EventSourceArn": arn}, region, False, [], None),
            ],
        }[split]

    if op_key == "lambda.PublishVersion":
        return {
            "train": [
                ("lam_pv_tr_1", True, f"publish a new version of Lambda {v['fn_name']} in {region}", {"FunctionName": v["fn_name"]}, region, False, [], None),
                ("lam_pv_tr_2", True, f"publish snapshot version of {v['fn_name']} in {region} with description {v['desc_lam']}", {"FunctionName": v["fn_name"], "Description": v["desc_lam"]}, region, False, [], None),
                ("lam_pv_tr_3", True, f"cut an immutable Lambda version from $LATEST of {v['fn_name']} in {region}", {"FunctionName": v["fn_name"]}, region, False, [], None),
                ("lam_pv_tr_c1", True, f"publish a Lambda function version in {region}", {}, region, True, ["FunctionName"], "Which Lambda function name do you want to publish a version for?"),
            ],
            "valid": [
                ("lam_pv_va_1", True, f"freeze current $LATEST code of {v['fn_name']} into a published version in {region}", {"FunctionName": v["fn_name"]}, region, False, [], None),
                ("lam_pv_va_2", True, f"release a Lambda version of {v['fn_name']} in {region} described as {v['desc_lam']}", {"FunctionName": v["fn_name"], "Description": v["desc_lam"]}, region, False, [], None),
                ("lam_pv_va_c1", True, f"create an immutable version of a Lambda function in {region}", {}, region, True, ["FunctionName"], "Please provide the Lambda function name."),
            ],
            "test": [
                ("lam_pv_te_1", True, f"snapshot version for serverless function {v['fn_name']} in {region}", {"FunctionName": v["fn_name"]}, region, False, [], None),
                ("lam_pv_te_2", True, f"publish version of {v['fn_name']} in {region} with description {v['desc_lam']}", {"FunctionName": v["fn_name"], "Description": v["desc_lam"]}, region, False, [], None),
                ("lam_pv_te_c1", True, f"publish a new function version in {region}", {}, region, True, ["FunctionName"], "Which function name should have a version published?"),
            ],
        }[split]

    if op_key == "lambda.DeleteFunction":
        return {
            "train": [
                ("lam_df_tr_1", True, f"delete Lambda function {v['fn_name']} in {region}", {"FunctionName": v["fn_name"]}, region, False, [], None),
                ("lam_df_tr_2", True, f"permanently remove serverless function {v['fn_name']} in {region}", {"FunctionName": v["fn_name"]}, region, False, [], None),
                ("lam_df_tr_q", True, f"delete version {v['qualifier']} of Lambda function {v['fn_name']} in {region}", {"FunctionName": v["fn_name"], "Qualifier": v["qualifier"]}, region, False, [], None),
                ("lam_df_tr_c1", True, f"delete a Lambda function in {region}", {}, region, True, ["FunctionName"], "Which Lambda function name do you want to permanently delete?"),
            ],
            "valid": [
                ("lam_df_va_1", True, f"permanently remove Lambda {v['fn_name']} in {region}", {"FunctionName": v["fn_name"]}, region, False, [], None),
                ("lam_df_va_q", True, f"remove only version {v['qualifier']} of Lambda {v['fn_name']} in {region}", {"FunctionName": v["fn_name"], "Qualifier": v["qualifier"]}, region, False, [], None),
                ("lam_df_va_c1", True, f"erase one of my serverless functions in {region}", {}, region, True, ["FunctionName"], "Please provide the exact Lambda function name to delete."),
            ],
            "test": [
                ("lam_df_te_1", True, f"remove Lambda function {v['fn_name']} version {v['qualifier']} in {region}", {"FunctionName": v["fn_name"], "Qualifier": v["qualifier"]}, region, False, [], None),
                ("lam_df_te_2", True, f"erase Lambda function {v['fn_name']} completely in {region}", {"FunctionName": v["fn_name"]}, region, False, [], None),
                ("lam_df_te_c1", True, f"destroy a Lambda function in {region}", {}, region, True, ["FunctionName"], "Which Lambda function name should be deleted?"),
            ],
        }[split]

    # ---------------- RDS ----------------
    if op_key == "rds.DescribeDBInstances":
        return {
            "train": [
                ("rds_dbi_tr_1", True, f"list RDS database instances in {region}", {}, region, False, [], None),
                ("rds_dbi_tr_2", False, f"which RDS database instances exist in {region}?", {}, region, False, [], None),
                ("rds_dbi_tr_3", True, f"show RDS database {v['db_id']} in {region}", {"DBInstanceIdentifier": v["db_id"]}, region, False, [], None),
                ("rds_dbi_tr_4", True, f"fetch up to {lim20} RDS DB instances in {region}", {"MaxRecords": lim20}, region, False, [], None),
            ],
            "valid": [
                ("rds_dbi_va_1", False, f"what RDS databases are running in {region}?", {}, region, False, [], None),
                ("rds_dbi_va_2", True, f"inspect RDS instance {v['db_id']} in {region}", {"DBInstanceIdentifier": v["db_id"]}, region, False, [], None),
                ("rds_dbi_va_3", True, f"list up to {lim20} RDS instances in {region}", {"MaxRecords": lim20}, region, False, [], None),
            ],
            "test": [
                ("rds_dbi_te_1", True, f"display all provisioned RDS instances for {region}", {}, region, False, [], None),
                ("rds_dbi_te_2", True, f"look up DB instance {v['db_id']} in {region}", {"DBInstanceIdentifier": v["db_id"]}, region, False, [], None),
                ("rds_dbi_te_3", True, f"retrieve up to {lim20} RDS databases in {region}", {"MaxRecords": lim20}, region, False, [], None),
            ],
        }[split]

    if op_key == "rds.DescribeDBClusters":
        return {
            "train": [
                ("rds_dbc_tr_1", True, f"list RDS Aurora clusters in {region}", {}, region, False, [], None),
                ("rds_dbc_tr_2", False, f"which Aurora DB clusters exist in {region}?", {}, region, False, [], None),
                ("rds_dbc_tr_3", True, f"show DB cluster {v['db_id']} in {region}", {"DBClusterIdentifier": v["db_id"]}, region, False, [], None),
                ("rds_dbc_tr_4", True, f"fetch up to {lim20} DB clusters in {region}", {"MaxRecords": lim20}, region, False, [], None),
            ],
            "valid": [
                ("rds_dbc_va_1", False, f"what Aurora or Multi-AZ DB clusters exist in {region}?", {}, region, False, [], None),
                ("rds_dbc_va_2", True, f"inspect DB cluster {v['db_id']} in {region}", {"DBClusterIdentifier": v["db_id"]}, region, False, [], None),
                ("rds_dbc_va_3", True, f"list up to {lim20} database clusters in {region}", {"MaxRecords": lim20}, region, False, [], None),
            ],
            "test": [
                ("rds_dbc_te_1", True, f"display my database clusters for {region}", {}, region, False, [], None),
                ("rds_dbc_te_2", True, f"get details for DB cluster {v['db_id']} in {region}", {"DBClusterIdentifier": v["db_id"]}, region, False, [], None),
                ("rds_dbc_te_3", True, f"retrieve up to {lim20} Aurora clusters in {region}", {"MaxRecords": lim20}, region, False, [], None),
            ],
        }[split]

    if op_key == "rds.DescribeDBSnapshots":
        return {
            "train": [
                ("rds_dbs_tr_1", True, f"list RDS database snapshots in {region}", {}, region, False, [], None),
                ("rds_dbs_tr_2", True, f"show snapshots for RDS instance {v['db_id']} in {region}", {"DBInstanceIdentifier": v["db_id"]}, region, False, [], None),
                ("rds_dbs_tr_auto", True, f"describe automated RDS snapshot {v['auto_db_snap_id']} in {region}", {"DBSnapshotIdentifier": v["auto_db_snap_id"], "SnapshotType": "automated"}, region, False, [], None),
                ("rds_dbs_tr_max", True, f"fetch up to {lim20} DB snapshots in {region}", {"MaxRecords": lim20}, region, False, [], None),
            ],
            "valid": [
                ("rds_dbs_va_1", True, f"show manual DB snapshots in {region}", {"SnapshotType": "manual"}, region, False, [], None),
                ("rds_dbs_va_auto", True, f"inspect automated snapshot {v['auto_db_snap_id']} in {region}", {"DBSnapshotIdentifier": v["auto_db_snap_id"], "SnapshotType": "automated"}, region, False, [], None),
                ("rds_dbs_va_2", True, f"list up to {lim20} snapshots for database {v['db_id']} in {region}", {"DBInstanceIdentifier": v["db_id"], "MaxRecords": lim20}, region, False, [], None),
            ],
            "test": [
                ("rds_dbs_te_1", True, f"display up to {lim20} RDS snapshots including shared ones in {region}", {"IncludeShared": True, "MaxRecords": lim20}, region, False, [], None),
                ("rds_dbs_te_2", True, f"look up manual DB snapshot {v['db_snap_id']} in {region}", {"DBSnapshotIdentifier": v["db_snap_id"], "SnapshotType": "manual"}, region, False, [], None),
                ("rds_dbs_te_3", True, f"check snapshots belonging to DB instance {v['db_id']} in {region}", {"DBInstanceIdentifier": v["db_id"]}, region, False, [], None),
            ],
        }[split]

    if op_key == "rds.DescribeDBEngineVersions":
        eng = v["engine"]
        return {
            "train": [
                ("rds_ev_tr_1", True, f"list available {eng} engine versions in RDS for {region}", {"Engine": eng}, region, False, [], None),
                ("rds_ev_tr_2", True, f"show default {eng} version in {region}", {"Engine": eng, "DefaultOnly": True}, region, False, [], None),
                ("rds_ev_tr_3", True, f"fetch up to {lim20} RDS engine versions for {eng} in {region}", {"Engine": eng, "MaxRecords": lim20}, region, False, [], None),
            ],
            "valid": [
                ("rds_ev_va_1", False, f"what {eng} engine versions exist in RDS for {region}?", {"Engine": eng}, region, False, [], None),
                ("rds_ev_va_2", True, f"check {eng} versions including deprecated ones in {region}", {"Engine": eng, "IncludeAll": True}, region, False, [], None),
                ("rds_ev_va_3", True, f"list up to {lim20} available RDS engine versions in {region}", {"MaxRecords": lim20}, region, False, [], None),
            ],
            "test": [
                ("rds_ev_te_1", True, f"display up to {lim20} available RDS database engine versions for {region}", {"MaxRecords": lim20}, region, False, [], None),
                ("rds_ev_te_2", True, f"find the default {eng} engine version in {region}", {"Engine": eng, "DefaultOnly": True}, region, False, [], None),
                ("rds_ev_te_3", True, f"inspect supported {eng} versions in {region}", {"Engine": eng}, region, False, [], None),
            ],
        }[split]

    if op_key == "rds.DescribeEvents":
        dur = v["duration_mins"]
        return {
            "train": [
                ("rds_de_tr_1", True, f"show recent RDS database events in {region}", {}, region, False, [], None),
                ("rds_de_tr_src1", True, f"show RDS events for DB instance {v['db_id']} in {region}", {"SourceIdentifier": v["db_id"], "SourceType": "db-instance"}, region, False, [], None),
                ("rds_de_tr_src2", True, f"check RDS events for DB snapshot {v['db_snap_id']} in {region}", {"SourceIdentifier": v["db_snap_id"], "SourceType": "db-snapshot"}, region, False, [], None),
                ("rds_de_tr_dur", True, f"list RDS events from the last {dur} minutes in {region}", {"Duration": dur}, region, False, [], None),
            ],
            "valid": [
                ("rds_de_va_1", True, f"check recent RDS maintenance notices in {region}", {}, region, False, [], None),
                ("rds_de_va_src", True, f"get events for DB cluster {v['db_id']} in {region}", {"SourceIdentifier": v["db_id"], "SourceType": "db-cluster"}, region, False, [], None),
                ("rds_de_va_dur", True, f"fetch up to {lim20} RDS events from the past {dur} minutes in {region}", {"Duration": dur, "MaxRecords": lim20}, region, False, [], None),
            ],
            "test": [
                ("rds_de_te_1", True, f"display RDS events from the last {dur} minutes in {region}", {"Duration": dur}, region, False, [], None),
                ("rds_de_te_src", True, f"inspect events for DB snapshot {v['db_snap_id']} in {region}", {"SourceIdentifier": v["db_snap_id"], "SourceType": "db-snapshot"}, region, False, [], None),
                ("rds_de_te_2", True, f"list up to {lim20} recent RDS events in {region}", {"MaxRecords": lim20}, region, False, [], None),
            ],
        }[split]

    if op_key == "rds.StartDBInstance":
        return {
            "train": [
                ("rds_start_tr_1", True, f"start RDS database {v['db_id']} in {region}", {"DBInstanceIdentifier": v["db_id"]}, region, False, [], None),
                ("rds_start_tr_2", True, f"bring stopped DB instance {v['db_id']} back up in {region}", {"DBInstanceIdentifier": v["db_id"]}, region, False, [], None),
                ("rds_start_tr_3", True, f"power on RDS instance {v['db_id']} in {region}", {"DBInstanceIdentifier": v["db_id"]}, region, False, [], None),
                ("rds_start_tr_c1", True, f"start a stopped RDS database in {region}", {}, region, True, ["DBInstanceIdentifier"], "Which RDS DB instance identifier do you want to start?"),
            ],
            "valid": [
                ("rds_start_va_1", True, f"wake up RDS instance {v['db_id']} in {region}", {"DBInstanceIdentifier": v["db_id"]}, region, False, [], None),
                ("rds_start_va_2", True, f"start database instance {v['db_id']} inside {region}", {"DBInstanceIdentifier": v["db_id"]}, region, False, [], None),
                ("rds_start_va_c1", True, f"bring up one of my stopped databases in {region}", {}, region, True, ["DBInstanceIdentifier"], "Please provide the RDS DB instance identifier."),
            ],
            "test": [
                ("rds_start_te_1", True, f"resume DB instance {v['db_id']} in {region}", {"DBInstanceIdentifier": v["db_id"]}, region, False, [], None),
                ("rds_start_te_2", True, f"turn on RDS database {v['db_id']} for {region}", {"DBInstanceIdentifier": v["db_id"]}, region, False, [], None),
                ("rds_start_te_c1", True, f"start an RDS database instance in {region}", {}, region, True, ["DBInstanceIdentifier"], "Which database identifier should be started?"),
            ],
        }[split]

    if op_key == "rds.StopDBInstance":
        return {
            "train": [
                ("rds_stop_tr_1", True, f"temporarily stop RDS database {v['db_id']} in {region}", {"DBInstanceIdentifier": v["db_id"]}, region, False, [], None),
                ("rds_stop_tr_2", True, f"shut down RDS instance {v['db_id']} temporarily in {region}", {"DBInstanceIdentifier": v["db_id"]}, region, False, [], None),
                ("rds_stop_tr_sn", True, f"stop RDS instance {v['db_id']} after taking snapshot {v['db_snap_id']} in {region}", {"DBInstanceIdentifier": v["db_id"], "DBSnapshotIdentifier": v["db_snap_id"]}, region, False, [], None),
                ("rds_stop_tr_c1", True, f"stop an RDS database in {region}", {}, region, True, ["DBInstanceIdentifier"], "Which RDS DB instance identifier do you want to stop?"),
            ],
            "valid": [
                ("rds_stop_va_1", True, f"pause RDS instance {v['db_id']} in {region}", {"DBInstanceIdentifier": v["db_id"]}, region, False, [], None),
                ("rds_stop_va_sn", True, f"pause DB {v['db_id']} and save final snapshot {v['db_snap_id']} before stopping in {region}", {"DBInstanceIdentifier": v["db_id"], "DBSnapshotIdentifier": v["db_snap_id"]}, region, False, [], None),
                ("rds_stop_va_c1", True, f"shut down a running database temporarily in {region}", {}, region, True, ["DBInstanceIdentifier"], "Please provide the RDS DB instance identifier to stop."),
            ],
            "test": [
                ("rds_stop_te_1", True, f"halt DB instance {v['db_id']} in {region}", {"DBInstanceIdentifier": v["db_id"]}, region, False, [], None),
                ("rds_stop_te_sn", True, f"stop RDS {v['db_id']} with pre-stop snapshot {v['db_snap_id']} in {region}", {"DBInstanceIdentifier": v["db_id"], "DBSnapshotIdentifier": v["db_snap_id"]}, region, False, [], None),
                ("rds_stop_te_c1", True, f"stop one of my RDS databases in {region}", {}, region, True, ["DBInstanceIdentifier"], "Which database identifier should be stopped?"),
            ],
        }[split]

    if op_key == "rds.RebootDBInstance":
        return {
            "train": [
                ("rds_reb_tr_1", True, f"reboot RDS database {v['db_id']} in {region}", {"DBInstanceIdentifier": v["db_id"]}, region, False, [], None),
                ("rds_reb_tr_2", True, f"restart database engine on {v['db_id']} in {region}", {"DBInstanceIdentifier": v["db_id"]}, region, False, [], None),
                ("rds_reb_tr_ff", True, f"reboot Multi-AZ RDS instance {v['db_id']} with force failover in {region}", {"DBInstanceIdentifier": v["db_id"], "ForceFailover": True}, region, False, [], None),
                ("rds_reb_tr_c1", True, f"reboot an RDS database in {region}", {}, region, True, ["DBInstanceIdentifier"], "Which RDS DB instance identifier do you want to reboot?"),
            ],
            "valid": [
                ("rds_reb_va_1", True, f"restart DB instance {v['db_id']} in {region}", {"DBInstanceIdentifier": v["db_id"]}, region, False, [], None),
                ("rds_reb_va_ff", True, f"reboot Multi-AZ database {v['db_id']} forcing failover in {region}", {"DBInstanceIdentifier": v["db_id"], "ForceFailover": True}, region, False, [], None),
                ("rds_reb_va_c1", True, f"restart one of my RDS databases in {region}", {}, region, True, ["DBInstanceIdentifier"], "Please specify the RDS DB instance identifier to reboot."),
            ],
            "test": [
                ("rds_reb_te_1", True, f"cycle RDS instance {v['db_id']} with failover in {region}", {"DBInstanceIdentifier": v["db_id"], "ForceFailover": True}, region, False, [], None),
                ("rds_reb_te_2", True, f"reboot RDS instance {v['db_id']} for maintenance in {region}", {"DBInstanceIdentifier": v["db_id"]}, region, False, [], None),
                ("rds_reb_te_c1", True, f"reboot a database instance in {region}", {}, region, True, ["DBInstanceIdentifier"], "Which database identifier should be rebooted?"),
            ],
        }[split]

    if op_key == "rds.CreateDBSnapshot":
        return {
            "train": [
                ("rds_cds_tr_1", True, f"create RDS snapshot {v['db_snap_id']} of database {v['db_id']} in {region}", {"DBInstanceIdentifier": v["db_id"], "DBSnapshotIdentifier": v["db_snap_id"]}, region, False, [], None),
                ("rds_cds_tr_2", True, f"save manual DB snapshot {v['db_snap_id']} for instance {v['db_id']} in {region}", {"DBInstanceIdentifier": v["db_id"], "DBSnapshotIdentifier": v["db_snap_id"]}, region, False, [], None),
                ("rds_cds_tr_c1", True, f"take a snapshot of RDS database {v['db_id']} in {region}", {"DBInstanceIdentifier": v["db_id"]}, region, True, ["DBSnapshotIdentifier"], "What identifier should be given to the new DB snapshot?"),
                ("rds_cds_tr_c2", True, f"create a database snapshot in {region}", {}, region, True, ["DBSnapshotIdentifier", "DBInstanceIdentifier"], "Please provide the DB instance identifier and snapshot identifier."),
            ],
            "valid": [
                ("rds_cds_va_1", True, f"snapshot DB instance {v['db_id']} as {v['db_snap_id']} in {region}", {"DBInstanceIdentifier": v["db_id"], "DBSnapshotIdentifier": v["db_snap_id"]}, region, False, [], None),
                ("rds_cds_va_c1", True, f"back up one of my RDS databases with a snapshot in {region}", {}, region, True, ["DBSnapshotIdentifier", "DBInstanceIdentifier"], "Which DB instance and snapshot name do you want to use?"),
                ("rds_cds_va_c2", True, f"make a snapshot named {v['db_snap_id']} in {region}", {"DBSnapshotIdentifier": v["db_snap_id"]}, region, True, ["DBInstanceIdentifier"], "Which RDS DB instance identifier do you want to snapshot?"),
            ],
            "test": [
                ("rds_cds_te_1", True, f"back up RDS database {v['db_id']} to snapshot {v['db_snap_id']} in {region}", {"DBInstanceIdentifier": v["db_id"], "DBSnapshotIdentifier": v["db_snap_id"]}, region, False, [], None),
                ("rds_cds_te_c1", True, f"make an RDS DB snapshot named {v['db_snap_id']} in {region}", {"DBSnapshotIdentifier": v["db_snap_id"]}, region, True, ["DBInstanceIdentifier"], "Which RDS DB instance identifier do you want to snapshot?"),
                ("rds_cds_te_c2", True, f"snapshot an RDS instance in {region}", {}, region, True, ["DBSnapshotIdentifier", "DBInstanceIdentifier"], "Which DB instance and snapshot identifier should be used?"),
            ],
        }[split]

    # ---------------- IAM (global_null -> region is ALWAYS None) ----------------
    if op_key == "iam.ListUsers":
        return {
            "train": [
                ("iam_lu_tr_1", True, "list all IAM users", {}, None, False, [], None),
                ("iam_lu_tr_2", False, "which IAM users exist in this AWS account?", {}, None, False, [], None),
                ("iam_lu_tr_3", True, f"list IAM users under path /teams/{v['tag']}/", {"PathPrefix": f"/teams/{v['tag']}/"}, None, False, [], None),
                ("iam_lu_tr_4", True, f"find IAM users whose path starts with /dept/{v['tag']}/", {"PathPrefix": f"/dept/{v['tag']}/"}, None, False, [], None),
                ("iam_lu_tr_5", True, f"show up to {lim200} IAM users", {"MaxItems": lim200}, None, False, [], None),
                ("iam_lu_tr_6", True, f"list up to {lim200} IAM users under path /teams/{v['tag']}/", {"PathPrefix": f"/teams/{v['tag']}/", "MaxItems": lim200}, None, False, [], None),
            ],
            "valid": [
                ("iam_lu_va_1", True, "show IAM user accounts in my AWS account", {}, None, False, [], None),
                ("iam_lu_va_2", True, f"fetch up to {lim200} IAM users", {"MaxItems": lim200}, None, False, [], None),
                ("iam_lu_va_3", True, f"list IAM users in path /eng/{v['tag']}/", {"PathPrefix": f"/eng/{v['tag']}/"}, None, False, [], None),
            ],
            "test": [
                ("iam_lu_te_1", True, "display all IAM user identities", {}, None, False, [], None),
                ("iam_lu_te_2", True, f"get IAM users with path prefix /orgs/{v['tag']}/", {"PathPrefix": f"/orgs/{v['tag']}/"}, None, False, [], None),
                ("iam_lu_te_3", True, f"return up to {lim200} IAM users", {"MaxItems": lim200}, None, False, [], None),
            ],
        }[split]

    if op_key == "iam.ListRoles":
        return {
            "train": [
                ("iam_lr_tr_1", True, "list all IAM roles", {}, None, False, [], None),
                ("iam_lr_tr_2", False, "which IAM roles exist in my AWS account?", {}, None, False, [], None),
                ("iam_lr_tr_3", True, f"list IAM roles under path /apps/{v['tag']}/", {"PathPrefix": f"/apps/{v['tag']}/"}, None, False, [], None),
                ("iam_lr_tr_4", True, f"find IAM roles in path /workloads/{v['tag']}/", {"PathPrefix": f"/workloads/{v['tag']}/"}, None, False, [], None),
                ("iam_lr_tr_5", True, f"show up to {lim200} IAM roles", {"MaxItems": lim200}, None, False, [], None),
                ("iam_lr_tr_6", True, f"fetch up to {lim200} IAM roles under /apps/{v['tag']}/", {"PathPrefix": f"/apps/{v['tag']}/", "MaxItems": lim200}, None, False, [], None),
            ],
            "valid": [
                ("iam_lr_va_1", True, "show IAM roles in my AWS account", {}, None, False, [], None),
                ("iam_lr_va_2", True, f"fetch up to {lim200} IAM roles", {"MaxItems": lim200}, None, False, [], None),
                ("iam_lr_va_3", True, f"inspect IAM roles under path /platform/{v['tag']}/", {"PathPrefix": f"/platform/{v['tag']}/"}, None, False, [], None),
            ],
            "test": [
                ("iam_lr_te_1", True, "display all IAM role definitions", {}, None, False, [], None),
                ("iam_lr_te_2", True, f"get IAM roles in path /services/{v['tag']}/", {"PathPrefix": f"/services/{v['tag']}/"}, None, False, [], None),
                ("iam_lr_te_3", True, f"retrieve up to {lim200} IAM roles", {"MaxItems": lim200}, None, False, [], None),
            ],
        }[split]

    if op_key == "iam.ListPolicies":
        return {
            "train": [
                ("iam_lp_tr_1", True, "list customer-managed IAM policies", {"Scope": "Local"}, None, False, [], None),
                ("iam_lp_tr_2", True, f"list up to {lim200} attached IAM policies", {"OnlyAttached": True, "MaxItems": lim200}, None, False, [], None),
                ("iam_lp_tr_3", True, f"list IAM policies under path /policies/{v['tag']}/", {"PathPrefix": f"/policies/{v['tag']}/"}, None, False, [], None),
                ("iam_lp_tr_4", True, f"show up to {lim200} customer-managed IAM policies", {"Scope": "Local", "MaxItems": lim200}, None, False, [], None),
                ("iam_lp_tr_5", True, f"show up to {lim200} AWS-managed IAM policies", {"Scope": "AWS", "MaxItems": lim200}, None, False, [], None),
                ("iam_lp_tr_6", True, f"list up to {lim200} permissions policies in path /policies/{v['tag']}/", {"PolicyUsageFilter": "PermissionsPolicy", "PathPrefix": f"/policies/{v['tag']}/", "MaxItems": lim200}, None, False, [], None),
            ],
            "valid": [
                ("iam_lp_va_1", True, f"inspect up to {lim200} AWS-managed IAM policies", {"Scope": "AWS", "MaxItems": lim200}, None, False, [], None),
                ("iam_lp_va_2", True, "list all IAM policies in the account", {}, None, False, [], None),
                ("iam_lp_va_3", True, f"inspect IAM policies under /custom/{v['tag']}/", {"PathPrefix": f"/custom/{v['tag']}/"}, None, False, [], None),
            ],
            "test": [
                ("iam_lp_te_1", True, f"display up to {lim200} attached customer-managed IAM policies", {"Scope": "Local", "OnlyAttached": True, "MaxItems": lim200}, None, False, [], None),
                ("iam_lp_te_2", True, "show permissions boundary IAM policies", {"PolicyUsageFilter": "PermissionsBoundary"}, None, False, [], None),
                ("iam_lp_te_3", True, f"fetch IAM policies under path /boundaries/{v['tag']}/", {"PathPrefix": f"/boundaries/{v['tag']}/"}, None, False, [], None),
            ],
        }[split]

    if op_key == "iam.GetUser":
        return {
            "train": [
                ("iam_gu_tr_1", True, f"show details for IAM user {v['user_name']}", {"UserName": v["user_name"]}, None, False, [], None),
                ("iam_gu_tr_2", True, f"look up IAM user profile {v['user_name']}", {"UserName": v["user_name"]}, None, False, [], None),
                ("iam_gu_tr_3", True, f"check metadata and ARN of user {v['user_name']}", {"UserName": v["user_name"]}, None, False, [], None),
                ("iam_gu_tr_self1", True, "show my current IAM user identity details", {}, None, False, [], None),
                ("iam_gu_tr_self2", False, "who am I as the current IAM user?", {}, None, False, [], None),
                ("iam_gu_tr_c1", True, "show IAM user details", {}, None, True, ["UserName"], "Which IAM user name do you want to inspect (or ask for your current IAM user)?"),
                ("iam_gu_tr_c2", True, "inspect an IAM user", {}, None, True, ["UserName"], "Which IAM user name do you want to inspect (or ask for your current IAM user)?"),
                ("iam_gu_tr_c3", True, "get details for an IAM user account", {}, None, True, ["UserName"], "Which IAM user name do you want to inspect (or ask for your current IAM user)?"),
                ("iam_gu_tr_c4", True, "check an IAM user profile", {}, None, True, ["UserName"], "Which IAM user name do you want to inspect (or ask for your current IAM user)?"),
                ("iam_gu_tr_c5", False, "which IAM user details should be shown?", {}, None, True, ["UserName"], "Which IAM user name do you want to inspect (or ask for your current IAM user)?"),
            ],
            "valid": [
                ("iam_gu_va_1", True, f"inspect IAM user {v['user_name']}", {"UserName": v["user_name"]}, None, False, [], None),
                ("iam_gu_va_self", True, "get details about my own IAM user", {}, None, False, [], None),
                ("iam_gu_va_c1", True, "look up an IAM user's account info", {}, None, True, ["UserName"], "Please provide the IAM user name to look up."),
                ("iam_gu_va_c2", True, "retrieve an IAM user's ARN and creation date", {}, None, True, ["UserName"], "Please provide the IAM user name to look up."),
            ],
            "test": [
                ("iam_gu_te_1", True, f"describe IAM user {v['user_name']}", {"UserName": v["user_name"]}, None, False, [], None),
                ("iam_gu_te_self", True, "check which IAM user I am currently signed in as", {}, None, False, [], None),
                ("iam_gu_te_c1", True, "retrieve details for an IAM user", {}, None, True, ["UserName"], "Which IAM user name should be inspected?"),
                ("iam_gu_te_c2", True, "fetch information for one IAM user", {}, None, True, ["UserName"], "Which IAM user name should be inspected?"),
            ],
        }[split]

    if op_key == "iam.GetRole":
        return {
            "train": [
                ("iam_gr_tr_1", True, f"show details for IAM role {v['role_name']}", {"RoleName": v["role_name"]}, None, False, [], None),
                ("iam_gr_tr_2", True, f"check trust policy of IAM role {v['role_name']}", {"RoleName": v["role_name"]}, None, False, [], None),
                ("iam_gr_tr_3", True, f"retrieve ARN and configuration for role {v['role_name']}", {"RoleName": v["role_name"]}, None, False, [], None),
                ("iam_gr_tr_c1", True, "show an IAM role's details", {}, None, True, ["RoleName"], "Which IAM role name do you want to inspect?"),
                ("iam_gr_tr_c2", True, "inspect an IAM role", {}, None, True, ["RoleName"], "Which IAM role name do you want to inspect?"),
                ("iam_gr_tr_c3", True, "read trust policy for an IAM role", {}, None, True, ["RoleName"], "Which IAM role name do you want to inspect?"),
                ("iam_gr_tr_c4", True, "check details of a role in IAM", {}, None, True, ["RoleName"], "Which IAM role name do you want to inspect?"),
                ("iam_gr_tr_c5", True, "fetch configuration for one IAM role", {}, None, True, ["RoleName"], "Which IAM role name do you want to inspect?"),
                ("iam_gr_tr_c6", True, "get metadata for an IAM role", {}, None, True, ["RoleName"], "Which IAM role name do you want to inspect?"),
            ],
            "valid": [
                ("iam_gr_va_1", True, f"inspect IAM role {v['role_name']}", {"RoleName": v["role_name"]}, None, False, [], None),
                ("iam_gr_va_2", True, f"view assume-role policy of {v['role_name']}", {"RoleName": v["role_name"]}, None, False, [], None),
                ("iam_gr_va_c1", True, "get trust policy of an IAM role", {}, None, True, ["RoleName"], "Please provide the IAM role name."),
                ("iam_gr_va_c2", True, "inspect one of my IAM roles", {}, None, True, ["RoleName"], "Please provide the IAM role name."),
            ],
            "test": [
                ("iam_gr_te_1", True, f"describe IAM role {v['role_name']}", {"RoleName": v["role_name"]}, None, False, [], None),
                ("iam_gr_te_2", True, f"look up assume-role document for {v['role_name']}", {"RoleName": v["role_name"]}, None, False, [], None),
                ("iam_gr_te_c1", True, "look up an IAM role", {}, None, True, ["RoleName"], "Which role name should be queried?"),
                ("iam_gr_te_c2", True, "retrieve details of a role in IAM", {}, None, True, ["RoleName"], "Which role name should be queried?"),
            ],
        }[split]

    if op_key == "iam.ListAttachedUserPolicies":
        return {
            "train": [
                ("iam_laup_tr_1", True, f"list managed policies attached to IAM user {v['user_name']}", {"UserName": v["user_name"]}, None, False, [], None),
                ("iam_laup_tr_2", True, f"show attached policies for user {v['user_name']}", {"UserName": v["user_name"]}, None, False, [], None),
                ("iam_laup_tr_3", True, f"list up to {lim200} managed policies attached to {v['user_name']}", {"UserName": v["user_name"], "MaxItems": lim200}, None, False, [], None),
                ("iam_laup_tr_c1", True, "show policies attached to an IAM user", {}, None, True, ["UserName"], "Which IAM user name do you want to list attached policies for?"),
                ("iam_laup_tr_c2", True, "list managed policies attached to an IAM user", {}, None, True, ["UserName"], "Which IAM user name do you want to list attached policies for?"),
                ("iam_laup_tr_c3", True, "check which managed policies are attached to a user", {}, None, True, ["UserName"], "Which IAM user name do you want to list attached policies for?"),
                ("iam_laup_tr_c4", True, "inspect attached user policies in IAM", {}, None, True, ["UserName"], "Which IAM user name do you want to list attached policies for?"),
                ("iam_laup_tr_c5", True, "get managed policies for one IAM user", {}, None, True, ["UserName"], "Which IAM user name do you want to list attached policies for?"),
                ("iam_laup_tr_c6", True, "find attached policies on an IAM identity", {}, None, True, ["UserName"], "Which IAM user name do you want to list attached policies for?"),
            ],
            "valid": [
                ("iam_laup_va_1", True, f"check attached managed policies for user {v['user_name']}", {"UserName": v["user_name"]}, None, False, [], None),
                ("iam_laup_va_2", True, f"fetch up to {lim200} attached policies for {v['user_name']}", {"UserName": v["user_name"], "MaxItems": lim200}, None, False, [], None),
                ("iam_laup_va_c1", True, "inspect managed policies on an IAM user", {}, None, True, ["UserName"], "Please specify the IAM user name."),
                ("iam_laup_va_c2", True, "view policies attached to a user account", {}, None, True, ["UserName"], "Please specify the IAM user name."),
            ],
            "test": [
                ("iam_laup_te_1", True, f"display managed policies attached to {v['user_name']}", {"UserName": v["user_name"]}, None, False, [], None),
                ("iam_laup_te_2", True, f"check managed policy attachments on IAM user {v['user_name']}", {"UserName": v["user_name"]}, None, False, [], None),
                ("iam_laup_te_c1", True, "list attached policies for a user", {}, None, True, ["UserName"], "Which user name should I check attached policies for?"),
                ("iam_laup_te_c2", True, "retrieve managed policies attached to one IAM user", {}, None, True, ["UserName"], "Which user name should I check attached policies for?"),
            ],
        }[split]

    if op_key == "iam.DeleteUser":
        return {
            "train": [
                ("iam_du_tr_1", True, f"delete IAM user {v['user_name']}", {"UserName": v["user_name"]}, None, False, [], None),
                ("iam_du_tr_2", True, f"permanently remove IAM user {v['user_name']}", {"UserName": v["user_name"]}, None, False, [], None),
                ("iam_du_tr_3", True, f"remove unused IAM identity {v['user_name']}", {"UserName": v["user_name"]}, None, False, [], None),
                ("iam_du_tr_c1", True, "delete an IAM user", {}, None, True, ["UserName"], "Which IAM user name do you want to permanently delete?"),
                ("iam_du_tr_c2", True, "remove an IAM user identity", {}, None, True, ["UserName"], "Which IAM user name do you want to permanently delete?"),
                ("iam_du_tr_c3", True, "permanently delete a user in IAM", {}, None, True, ["UserName"], "Which IAM user name do you want to permanently delete?"),
                ("iam_du_tr_c4", True, "erase an old IAM user account", {}, None, True, ["UserName"], "Which IAM user name do you want to permanently delete?"),
                ("iam_du_tr_c5", True, "clean up a deactivated IAM user", {}, None, True, ["UserName"], "Which IAM user name do you want to permanently delete?"),
            ],
            "valid": [
                ("iam_du_va_1", True, f"permanently delete IAM user {v['user_name']}", {"UserName": v["user_name"]}, None, False, [], None),
                ("iam_du_va_2", True, f"remove IAM account {v['user_name']}", {"UserName": v["user_name"]}, None, False, [], None),
                ("iam_du_va_c1", True, "remove one of my IAM users", {}, None, True, ["UserName"], "Please provide the exact IAM user name to delete."),
                ("iam_du_va_c2", True, "purge an IAM user account", {}, None, True, ["UserName"], "Please provide the exact IAM user name to delete."),
            ],
            "test": [
                ("iam_du_te_1", True, f"erase IAM user {v['user_name']}", {"UserName": v["user_name"]}, None, False, [], None),
                ("iam_du_te_2", True, f"delete user identity {v['user_name']} from IAM", {"UserName": v["user_name"]}, None, False, [], None),
                ("iam_du_te_c1", True, "delete a user identity in IAM", {}, None, True, ["UserName"], "Which IAM user name should be deleted?"),
            ],
        }[split]

    if op_key == "iam.DeleteRole":
        return {
            "train": [
                ("iam_dr_tr_1", True, f"delete IAM role {v['role_name']}", {"RoleName": v["role_name"]}, None, False, [], None),
                ("iam_dr_tr_2", True, f"permanently remove IAM role {v['role_name']}", {"RoleName": v["role_name"]}, None, False, [], None),
                ("iam_dr_tr_3", True, f"remove unused IAM role {v['role_name']}", {"RoleName": v["role_name"]}, None, False, [], None),
                ("iam_dr_tr_c1", True, "delete an IAM role", {}, None, True, ["RoleName"], "Which IAM role name do you want to permanently delete?"),
                ("iam_dr_tr_c2", True, "remove an obsolete IAM role", {}, None, True, ["RoleName"], "Which IAM role name do you want to permanently delete?"),
                ("iam_dr_tr_c3", True, "permanently delete a role in IAM", {}, None, True, ["RoleName"], "Which IAM role name do you want to permanently delete?"),
                ("iam_dr_tr_c4", True, "erase an unused IAM role", {}, None, True, ["RoleName"], "Which IAM role name do you want to permanently delete?"),
                ("iam_dr_tr_c5", True, "clean up a deprecated IAM role", {}, None, True, ["RoleName"], "Which IAM role name do you want to permanently delete?"),
            ],
            "valid": [
                ("iam_dr_va_1", True, f"permanently delete IAM role {v['role_name']}", {"RoleName": v["role_name"]}, None, False, [], None),
                ("iam_dr_va_2", True, f"remove IAM role definition {v['role_name']}", {"RoleName": v["role_name"]}, None, False, [], None),
                ("iam_dr_va_c1", True, "remove one of my IAM roles", {}, None, True, ["RoleName"], "Please provide the exact IAM role name to delete."),
                ("iam_dr_va_c2", True, "purge an IAM role", {}, None, True, ["RoleName"], "Please provide the exact IAM role name to delete."),
            ],
            "test": [
                ("iam_dr_te_1", True, f"erase IAM role {v['role_name']}", {"RoleName": v["role_name"]}, None, False, [], None),
                ("iam_dr_te_2", True, f"delete role {v['role_name']} from IAM", {"RoleName": v["role_name"]}, None, False, [], None),
                ("iam_dr_te_c1", True, "delete a role in IAM", {}, None, True, ["RoleName"], "Which IAM role name should be deleted?"),
            ],
        }[split]

    raise ValueError(f"No V3 template definition found for ready operation: {op_key}")


def verify_all_ready_ops_covered(bundle: CatalogueBundle) -> None:
    """Ensure every ready operation in the V3 catalogue has train, valid, and test templates."""
    missing: list[str] = []
    dummy_v = _synth_values("train", random.Random(0))
    for op_key in bundle.ready_by_name:
        for sp in ("train", "valid", "test"):
            try:
                scenarios = _build_scenarios_for_op(op_key, sp, "us-east-1", dummy_v)
                if not scenarios:
                    missing.append(f"{op_key}:{sp}")
            except Exception:
                missing.append(f"{op_key}:{sp}")
    if missing:
        raise RuntimeError(f"Template coverage gaps for ready operations: {missing}")


def generate_examples_for_op(
    op_meta: dict[str, Any],
    split: str,
    target_count: int,
    rng: random.Random,
    seen_utterances: set[str],
    *,
    target_clarification_share: float = 0.2,
) -> list[GeneratedExample]:
    """Generate deterministic, unique examples for one ready operation in a given split."""
    op_key = f"{op_meta['service']}.{op_meta['operation']}"
    svc = op_meta["service"]
    op_name = op_meta["operation"]
    prefixes = SPLIT_PREFIXES[split]

    results: list[GeneratedExample] = []
    attempts = 0
    max_attempts = max(120, target_count * 40)

    # Probe scenario counts once to balance complete vs clarification quotas cleanly.
    probe_v = _synth_values(split, random.Random(0))
    probe_scenarios = _build_scenarios_for_op(op_key, split, REGIONS[0], probe_v)
    has_clar = any(row[5] for row in probe_scenarios)
    has_comp = any(not row[5] for row in probe_scenarios)

    desired_clar = int(round(target_count * target_clarification_share)) if (has_clar and has_comp) else (target_count if has_clar else 0)
    if has_clar and target_count >= 4 and desired_clar == 0:
        desired_clar = 1
    clar_count = 0
    comp_count = 0
    desired_comp = target_count - desired_clar

    # Cursor per scenario type to ensure balanced round-robin coverage across all templates.
    comp_cursor = 0
    clar_cursor = 0
    consecutive_clar_misses = 0

    while len(results) < target_count and attempts < max_attempts:
        attempts += 1
        region = rng.choice(REGIONS)
        v = _synth_values(split, rng)
        scenarios = _build_scenarios_for_op(op_key, split, region, v)
        comp_rows = [s for s in scenarios if not s[5]]
        clar_rows = [s for s in scenarios if s[5]]

        # Choose clarification or complete according to remaining quota, falling back if clar pool saturates.
        pick_clar = (
            bool(clar_rows)
            and clar_count < desired_clar
            and consecutive_clar_misses < len(clar_rows) * len(prefixes) * 2
        )
        if not comp_rows:
            pick_clar = True

        if pick_clar:
            row = clar_rows[clar_cursor % len(clar_rows)]
            clar_cursor += 1
        else:
            row = comp_rows[comp_cursor % len(comp_rows)]
            comp_cursor += 1

        tpl_id, allow_prefix, body, params, eff_region, needs_clar, missing_fields, clar_q = row
        prefix = rng.choice(prefixes) if allow_prefix else ""
        user_text = prefix + body

        if user_text in seen_utterances:
            if pick_clar:
                consecutive_clar_misses += 1
            continue

        if pick_clar:
            consecutive_clar_misses = 0
            clar_count += 1
        else:
            comp_count += 1

        seen_utterances.add(user_text)
        answer = _make_answer(
            svc,
            op_name,
            eff_region,
            params,
            needs_clarification=needs_clar,
            missing_fields=missing_fields,
            clarification_question=clar_q,
        )
        results.append(
            GeneratedExample(
                operation_key=op_key,
                split=split,
                template_id=tpl_id,
                scenario="clarification" if needs_clar else "complete",
                user_text=user_text,
                answer=answer,
            )
        )

    return results
