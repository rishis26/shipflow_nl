
import json
from pathlib import Path

import botocore.session


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "specs"
OUTPUT_FILE = OUTPUT_DIR / "aws_operations.json"

TARGET_SERVICES = ["ec2", "s3", "lambda", "rds", "iam"]


def serialize_shape(shape, depth=0):
    """Convert Botocore parameter shapes into JSON-compatible data."""

    if shape is None:
        return None

    if depth > 5:
        return {"type": shape.type_name, "truncated": True}

    result = {
        "type": shape.type_name
    }

    if shape.type_name == "structure":
        result["required"] = shape.required_members
        result["members"] = {
            name: serialize_shape(member, depth + 1)
            for name, member in shape.members.items()
        }

    elif shape.type_name == "list":
        result["member"] = serialize_shape(
            shape.member, depth + 1
        )

    elif shape.type_name == "map":
        result["key"] = serialize_shape(
            shape.key, depth + 1
        )
        result["value"] = serialize_shape(
            shape.value, depth + 1
        )

    return result


def main():
    session = botocore.session.get_session()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    exported_services = {}

    for service_name in TARGET_SERVICES:
        service = session.get_service_model(service_name)

        operations = {}

        for operation_name in service.operation_names:
            operation = service.operation_model(operation_name)
            input_shape = operation.input_shape

            operations[operation_name] = {
                "required_parameters": (
                    input_shape.required_members
                    if input_shape else []
                ),
                "parameters": (
                    {
                        name: serialize_shape(shape)
                        for name, shape in input_shape.members.items()
                    }
                    if input_shape else {}
                )
            }

        exported_services[service_name] = {
            "operation_count": len(operations),
            "operations": operations
        }

        print(
            f"Exported {service_name}: "
            f"{len(operations)} operations"
        )

    output = {
        "project": "ShipFlow NL",
        "source": "Botocore service models",
        "services": exported_services
    }

    OUTPUT_FILE.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8"
    )

    print("\nExport completed!")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

