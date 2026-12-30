import torch.nn as nn


class MomentClassifier(nn.Module):
    def __init__(self, num_channels, num_classes, model_name="AutonLab/MOMENT-1-base", freeze_encoder=False, **kwargs):
        super().__init__()
        from momentfm import MOMENTPipeline
        self.pipe = MOMENTPipeline.from_pretrained(
            model_name,
            model_kwargs={"task_name": "classification", "n_channels": num_channels, "num_class": num_classes},
        )
        self.pipe.init()
        if freeze_encoder:
            for p in self.pipe.parameters():
                p.requires_grad = False
            for p in self.pipe.classification_head.parameters():
                p.requires_grad = True

    def forward(self, x):
        out = self.pipe(x_enc=x)
        return out.logits if hasattr(out, "logits") else out[0]
