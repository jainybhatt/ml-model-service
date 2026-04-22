import joblib
import logging
from pathlib import Path

logger = logging.getLogger("model-registry")

class ModelRegistry:
    """ Centralized model loading and access."""

    def __init__(self, models_dir: str = 'models'):
        self.models = {}
        self.metadata = {}
        self.models_dir = Path(models_dir)
    
    def load(self, name: str, filename: str, model_type: str, version:str ):
        """ Load a model and register its metadata. """
        path = self.models_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        
        self.models[name] = joblib.load(path)
        self.metadata[name] = {
            "name": name,
            "filename": filename,
            "type": model_type,
            "version": version,
            "pipeline_steps":[
                step[0] for step in self.models[name].steps
            ] if hasattr(self.models[name], "steps") else []
        }
        logger.info(f"Loaded model:  {name} (v{version})")
    
    def get(self, name: str):
        """ Get a loaded model by name."""
        if name not in self.models:
            raise KeyError(f'Model "{name} not found. Available: {list(self.models.keys())}"')
        return self.models[name]
    
    def info(self, name: str) -> dict:
        """Get metadata for a model."""
        if name not in self.metadata:
            raise KeyError(f"Model '{name}' not found.")
        return self.metadata[name]

    def list_models(self) -> list:
        """List all registered models."""
        return list(self.metadata.values())