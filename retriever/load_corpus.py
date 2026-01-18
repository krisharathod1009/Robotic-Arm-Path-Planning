import json
import yaml
import os

def load_text_from_file(path):
    ext = os.path.splitext(path)[1]

    with open(path, 'r', encoding='utf-8') as f:
        if ext == ".json":
            data = json.load(f)
            return json.dumps(data, indent=2)
        elif ext in [".yaml", ".yml"]:
            data = yaml.safe_load(f)
            return yaml.dump(data, default_flow_style=False)
        else:
            return ""
