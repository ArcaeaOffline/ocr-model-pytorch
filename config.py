from src.config import (
    LabelsConfig,
    MiscConfig,
    ModelConfig,
    OnnxConfig,
    SamplesConfig,
    TrainingConfig,
)

SAMPLES = SamplesConfig()
LABELS = LabelsConfig()
MODEL = ModelConfig()
TRAINING = TrainingConfig()
MISC = MiscConfig()

ONNX = OnnxConfig(
    pytorch_model_path=MODEL.save_early_stop_path,
    version=(1, 0, 3),
)
