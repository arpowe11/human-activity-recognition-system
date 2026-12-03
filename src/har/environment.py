import sys, json, platform
import tensorflow as tf, keras
import numpy as np
import pandas as pd
import sklearn

def capture_environment(out_path):
    """Record the exact library versions and platform this run used, and write them to out_path."""
    env = {
        'python': sys.version.split()[0], 'tensorflow': tf.__version__,
        'keras': keras.__version__, 'numpy': np.__version__,
        'pandas': pd.__version__, 'sklearn': sklearn.__version__,
        'platform': platform.platform(),
        'gpu': [d.name for d in tf.config.list_physical_devices('GPU')],
    }
    print(json.dumps(env, indent=2))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(env, indent=2))
    return env
