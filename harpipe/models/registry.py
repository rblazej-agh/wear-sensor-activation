from .tinyhar import TinyHAR, TinierHAR
from .cnn import ConvCNN
from .rnn import LSTMClassifier
from .transformer import TinyTransformer

MODEL_REGISTRY = {
    "tinierhar": TinierHAR,
    "tinyhar": TinyHAR,
    "cnn": ConvCNN,
    "lstm": LSTMClassifier,
    "transformer": TinyTransformer,
}

try:
    from .moment import MomentClassifier
    MODEL_REGISTRY["moment"] = MomentClassifier
except Exception:
    pass

try:
    from .whar_wrapper import build_whar_model, whar_models
    from whar_models import WHARModelID

    def _make_whar(model_key):
        def factory(num_channels, num_classes, window_length=200, **kwargs):
            return build_whar_model(model_key, num_channels, num_classes, window_length, **kwargs)
        return factory

    for mid in WHARModelID:
        MODEL_REGISTRY[f"whar:{mid.value.upper()}"] = _make_whar(mid.name)
except Exception:
    pass


def build_model(name, num_channels, num_classes, **kwargs):
    if name not in MODEL_REGISTRY:
        raise KeyError(f"unknown model '{name}', known: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](num_channels=num_channels, num_classes=num_classes, **kwargs)
