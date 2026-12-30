import os
import sys

_THIRD_PARTY = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "third_party", "whar-models", "src")
)
try:
    import whar_models  # noqa: F401
except ImportError:
    if os.path.isdir(_THIRD_PARTY):
        sys.path.insert(0, _THIRD_PARTY)
    import whar_models  # noqa: F401

from whar_models import WHARModelID, build_model as _whar_build


def build_whar_model(model_key, num_channels, num_classes, window_length, **kwargs):
    mid = WHARModelID[model_key]
    return _whar_build(mid, input_channels=num_channels, window_length=window_length, num_classes=num_classes, **kwargs)
