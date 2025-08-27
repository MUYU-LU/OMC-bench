# calculator_factory.py
import json
import os

class CalculatorFactory:
    @staticmethod
    def from_config(model_name, config_json="calculator_defs.json"):
        """
        从模型名和json配置文件，返回ASE兼容的calculator对象。
        """
        with open(config_json) as f:
            models = json.load(f)
        assert model_name in models, f"Model '{model_name}' not found in {config_json}!"

        entry = models[model_name]
        arch = entry["arch"]
        model_path = entry["path"].replace("$HOME", os.environ.get("HOME", ""))
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"

        if arch == "sevenn":
            from sevenn.calculator import SevenNetCalculator
            return SevenNetCalculator(model=model, device=cuda)
        elif arch == "mace_mp":
            from mace.calculators import mace_mp
            return mace_mp(model=model_path, dispersion=True, device=device)
        # ...可以继续扩展更多模型
        else:
            raise NotImplementedError(f"Model arch '{arch}' not supported!")

