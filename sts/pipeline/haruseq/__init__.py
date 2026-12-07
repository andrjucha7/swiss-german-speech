"""Training-sequence pieces for Haru-4B: text grid, prompt prefix, ASR and latent caches.

Built in S3, reused by S4/S5. Pure-numpy modules import without torch; the
pod-only modules (asr, latents, teacher) import torch lazily.
"""
