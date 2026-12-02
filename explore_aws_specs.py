
import botocore.session


def main():
    print("=" * 55)
    print("       SHIPFLOW NL - AWS SPECIFICATION EXPLORER")
    print("=" * 55)

    session = botocore.session.get_session()

    # Discover AWS services
    services = session.get_available_services()

    print(f"\nTotal AWS services available: {len(services)}")

    selected_services = ["ec2", "s3", "lambda", "rds", "iam"]

    for service_name in selected_services:
        print(f"\n{'=' * 55}")
        print(f"SERVICE: {service_name.upper()}")
        print("=" * 55)

        service_model = session.get_service_model(service_name)

        operations = service_model.operation_names

        print(f"Total operations: {len(operations)}")

        # Display a few operations
        for operation_name in operations[:8]:
            operation = service_model.operation_model(operation_name)
            input_shape = operation.input_shape

            print(f"\nOperation: {operation_name}")

            if input_shape:
                required = input_shape.required_members
                parameters = input_shape.members

                print("Required parameters:", required or "None")

                print("Available parameters:")

                for param_name, shape in parameters.items():
                    print(
                        f"  - {param_name}: "
                        f"{shape.type_name}"
                    )
            else:
                print("No input parameters")

    print("\n" + "=" * 55)
    print("AWS SPECIFICATION EXPLORATION COMPLETE")
    print("=" * 55)


if __name__ == "__main__":
    main()
