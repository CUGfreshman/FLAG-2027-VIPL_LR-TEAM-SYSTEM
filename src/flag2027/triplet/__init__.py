"""Final-layer embedding-head branch trained on English identity pairs."""
from .model import make_model, load_projection, compose_inputs, project_inputs

__all__ = ['make_model', 'load_projection', 'compose_inputs', 'project_inputs']
