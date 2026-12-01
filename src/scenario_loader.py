from pathlib import Path
import yaml


def load_demo_scenarios(scenario_path="data/demo_scenarios.yaml"):
    """
    Load demo scenarios from YAML.

    Demo scenarios make the product easier to explain and test.
    """

    path = Path(scenario_path)

    if not path.exists():
        return []

    with open(path, "r") as file:
        data = yaml.safe_load(file)

    if data is None:
        return []

    return data.get("scenarios", [])