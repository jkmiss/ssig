"""ssig: score public Internet-shutdown signals per network, per hour.

The pipeline: collect -> hourly grid -> baseline and state -> reference ->
metrics. On top of that, latent-class (Dawid-Skene) and HMM estimates that
don't need any ground truth.
"""
__version__ = "0.1.0"
