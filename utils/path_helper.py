"""Utility to ensure project root is in Python path for imports."""
import sys
from pathlib import Path


def ensure_project_root_in_path():
    """
    Ensure the project root directory is in sys.path.
    
    This allows scripts to import from the project root (e.g., config)
    regardless of where they are located or how they are executed.
    """
    # Get the project root (parent of this file's parent)
    # This file should be at: project_root/utils/path_helper.py
    # Or if in root: project_root/path_helper.py
    current_file = Path(__file__).resolve()
    
    # If this file is in project root, parent is project root
    # If this file is in utils/, parent.parent is project root
    project_root = current_file.parent
    if current_file.parent.name == 'utils':
        project_root = current_file.parent.parent
    
    # Add to sys.path if not already there
    project_root_str = str(project_root)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    
    return project_root

