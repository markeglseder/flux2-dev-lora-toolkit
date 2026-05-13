"""
Test for Phase 4.1 Gradio App Foundation.

Verifies that the basic app structure and tabs are working correctly.
"""

import pytest
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestGradioAppFoundation:
    """Test the Gradio app foundation components."""

    def test_lora_training_app_initialization(self):
        """Test that LoRATrainingApp initializes correctly."""
        from flux2_lora.ui.gradio_app import LoRATrainingApp

        app = LoRATrainingApp()

        # Check initial state
        assert app.training_state["is_training"] is False
        assert app.training_state["status_message"] == "Ready to train"
        assert app.uploaded_files == {}
        assert app.session_id is None

    def test_app_state_management(self):
        """Test app state management methods."""
        from flux2_lora.ui.gradio_app import LoRATrainingApp

        app = LoRATrainingApp()

        # Test state updates
        app.update_training_state("current_step", 100)
        assert app.get_training_state("current_step") == 100

        app.update_training_state("status_message", "Training in progress")
        assert app.get_training_state("status_message") == "Training in progress"

        # Test default values
        assert app.get_training_state("nonexistent_key", "default") == "default"

    def test_file_management(self):
        """Test file upload management."""
        from flux2_lora.ui.gradio_app import LoRATrainingApp

        app = LoRATrainingApp()

        # Test file registration
        test_path = Path("/tmp/test_file.zip")
        file_id = app.register_uploaded_file(test_path, "dataset")

        assert file_id.startswith("dataset_")
        assert app.get_uploaded_file(file_id) == test_path

        # Test cleanup (should not remove non-existent files)
        initial_count = len(app.uploaded_files)
        app.cleanup_uploaded_files(keep_recent=0)
        # Files don't actually exist, so they should remain
        assert len(app.uploaded_files) == initial_count

    def test_reset_training_state(self):
        """Test training state reset."""
        from flux2_lora.ui.gradio_app import LoRATrainingApp

        app = LoRATrainingApp()

        # Modify state
        app.update_training_state("is_training", True)
        app.update_training_state("current_step", 500)

        # Reset
        app.reset_training_state()

        # Check reset
        assert app.get_training_state("is_training") is False
        assert app.get_training_state("current_step") == 0
        assert app.get_training_state("status_message") == "Ready to train"

    def test_custom_css_generation(self):
        """Test that custom CSS is generated."""
        from flux2_lora.ui.gradio_app import LoRATrainingApp

        app = LoRATrainingApp()
        css = app._get_custom_css()

        assert isinstance(css, str)
        assert len(css) > 0
        assert ".app-header" in css
        assert ".main-tabs" in css

    def test_interface_creation(self):
        """Test that the Gradio interface can be created."""
        from flux2_lora.ui.gradio_app import LoRATrainingApp

        app = LoRATrainingApp()

        # This should not raise an exception
        interface = app.create_interface()

        # Check that interface was created (basic check)
        assert interface is not None

    def test_tab_imports(self):
        """Test that all tab modules can be imported."""
        try:
            from flux2_lora.ui.training_tab import create_training_tab
            from flux2_lora.ui.evaluation_tab import create_evaluation_tab
            from flux2_lora.ui.dataset_tab import create_dataset_tab

            assert callable(create_training_tab)
            assert callable(create_evaluation_tab)
            assert callable(create_dataset_tab)

        except ImportError as e:
            pytest.fail(f"Failed to import tab modules: {e}")

    def test_ui_package_exports(self):
        """Test that UI package exports are correct."""
        from flux2_lora.ui import (
            LoRATrainingApp,
            create_training_tab,
            create_evaluation_tab,
            create_dataset_tab,
        )

        assert LoRATrainingApp is not None
        assert create_training_tab is not None
        assert create_evaluation_tab is not None
        assert create_dataset_tab is not None
