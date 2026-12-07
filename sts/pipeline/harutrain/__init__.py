"""Stage A LoRA training for Haru-4B (S4, reused in S6).

``stretch``: which frames to train and hold out. ``batch``: training examples
and the loss targets in numpy. ``lora``: attach, freeze, checksum, save and
load adapters. ``loss``: text CE + flow matching at h=0 through the frozen
head. ``train``: the loop and the pod CLI. Only numbers leave these modules.
"""
