# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Create, inspect and terminate the smoke-test GPU pod through the RunPod GraphQL API.

Reads RUNPOD_API_KEY from the environment and never prints it.

    python -m policies.async_rlm.pod.runpod create --public-key ~/.ssh/pod.pub
    python -m policies.async_rlm.pod.runpod status <pod id>
    python -m policies.async_rlm.pod.runpod terminate <pod id>
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

API = "https://api.runpod.io/graphql"
IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
GPUS = ("NVIDIA A40", "NVIDIA RTX A6000", "NVIDIA L40S", "NVIDIA L40", "NVIDIA RTX 6000 Ada Generation",
        "NVIDIA GeForce RTX 4090", "NVIDIA GeForce RTX 5090")
POD_FIELDS = "id name desiredStatus costPerHr gpuCount machine { gpuDisplayName } " \
    "runtime { uptimeInSeconds ports { ip isIpPublic privatePort publicPort type } }"


def graphql(query: str, variables: dict | None = None) -> dict:
    body = json.dumps({"query": query, "variables": variables or {}}).encode()
    request = urllib.request.Request(API, body, {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.environ['RUNPOD_API_KEY']}",
        "User-Agent": "async-rlm-smoke",
    })
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.loads(response.read())
    if payload.get("errors"):
        raise RuntimeError(json.dumps(payload["errors"])[:500])
    return payload["data"]


def create(public_key: str, name: str, disk_gb: int, cuda: list[str] | None) -> dict:
    mutation = """mutation($input: PodFindAndDeployOnDemandInput) {
        podFindAndDeployOnDemand(input: $input) { %s } }""" % POD_FIELDS
    errors = []
    for cloud, gpu in [(cloud, gpu) for cloud in ("SECURE", "COMMUNITY") for gpu in GPUS]:
        spec = {
            "cloudType": cloud, "gpuCount": 1, "gpuTypeId": gpu, "name": name, "imageName": IMAGE,
            "containerDiskInGb": disk_gb, "volumeInGb": 0, "minVcpuCount": 4, "minMemoryInGb": 24,
            "ports": "22/tcp", "supportPublicIp": True, "startSsh": True,
            "env": [{"key": "PUBLIC_KEY", "value": public_key},
                    {"key": "NVIDIA_DRIVER_CAPABILITIES", "value": "all"},
                    {"key": "OMNI_KIT_ACCEPT_EULA", "value": "YES"},
                    {"key": "ACCEPT_EULA", "value": "Y"}],
        }
        if cuda:
            spec["allowedCudaVersions"] = cuda
        try:
            return graphql(mutation, {"input": spec})["podFindAndDeployOnDemand"]
        except RuntimeError as exc:
            errors.append(f"{cloud} {gpu}: {exc[:80] if isinstance(exc, str) else str(exc)[:120]}")
    raise RuntimeError("no GPU available: " + " | ".join(errors))


def status(pod_id: str) -> dict | None:
    return graphql("query($input: PodFilter) { pod(input: $input) { %s } }" % POD_FIELDS, {"input": {"podId": pod_id}})["pod"]


def ssh_endpoint(pod: dict) -> tuple[str, int] | None:
    for port in (pod.get("runtime") or {}).get("ports") or []:
        if port["privatePort"] == 22 and port["isIpPublic"]:
            return port["ip"], port["publicPort"]
    return None


def wait_ssh(pod_id: str, timeout_s: float = 1200.0) -> tuple[str, int]:
    start = time.monotonic()
    while time.monotonic() - start < timeout_s:
        pod = status(pod_id)
        endpoint = ssh_endpoint(pod) if pod else None
        if endpoint:
            return endpoint
        time.sleep(10)
    raise TimeoutError("pod exposed no public SSH port in time")


def terminate(pod_id: str) -> None:
    graphql("mutation($input: PodTerminateInput!) { podTerminate(input: $input) }", {"input": {"podId": pod_id}})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("create")
    make.add_argument("--public-key", type=Path, required=True)
    make.add_argument("--name", default="async-rlm-smoke")
    make.add_argument("--disk-gb", type=int, default=150)
    make.add_argument("--cuda", nargs="+", default=None,
                      help="restrict host CUDA versions; Isaac Sim 5.0/5.1 crash in RTX start-up on 595 drivers")
    for name in ("status", "wait-ssh", "terminate"):
        commands.add_parser(name).add_argument("pod_id")
    commands.add_parser("account")
    args = parser.parse_args()
    if args.command == "create":
        print(json.dumps(create(args.public_key.read_text().strip(), args.name, args.disk_gb, args.cuda)))
    elif args.command == "status":
        print(json.dumps(status(args.pod_id)))
    elif args.command == "wait-ssh":
        host, port = wait_ssh(args.pod_id)
        print(json.dumps({"ip": host, "port": port}))
    elif args.command == "terminate":
        terminate(args.pod_id)
        print(json.dumps({"terminated": args.pod_id, "pods_left": [p["id"] for p in pods()]}))
    else:
        print(json.dumps(graphql("{ myself { clientBalance currentSpendPerHr } }")["myself"]))


def pods() -> list[dict]:
    return graphql("{ myself { pods { id desiredStatus } } }")["myself"]["pods"]


if __name__ == "__main__":
    main()
