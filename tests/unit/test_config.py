"""
Test configuration management
"""

import os
from pathlib import Path

import pytest
import yaml

from sciagent.utils.config import Config, AgentConfig, load_config


def test_config_creation():
    """Test creating a default configuration"""
    config = Config()

    # Agents are initialized
    assert config.science_agent is not None
    assert config.coding_agent is not None
    assert config.overseer_agent is not None

    # Directories are created/initialized
    assert config.cache_dir is not None
    assert config.data_dir is not None
    assert isinstance(config.cache_dir, Path)
    assert isinstance(config.data_dir, Path)
    assert config.cache_dir.exists()
    assert config.data_dir.exists()


def test_agent_config():
    """Test agent configuration"""
    agent_config = AgentConfig(
        enabled=True,
        model="test-model",
        temperature=0.5,
        max_tokens=1000,
    )

    assert agent_config.enabled is True
    assert agent_config.model == "test-model"
    assert agent_config.temperature == 0.5
    assert agent_config.max_tokens == 1000


def test_config_paths():
    """Test that config creates necessary directories"""
    config = Config()

    assert config.cache_dir.is_dir()
    assert config.data_dir.is_dir()
    assert config.experiments_dir.is_dir()


def test_config_features():
    """Test feature flags"""
    config = Config()

    assert config.enable_extended_thinking is True
    assert config.enable_reflexion is True
    assert config.enable_debate is True


def test_config_to_from_yaml_roundtrip(tmp_path: Path):
    """Config should round-trip through to_yaml/from_yaml preserving key fields."""
    config_path = tmp_path / "config.yaml"

    # Customize some key fields so we can verify they persist
    config = Config()
    # Agent models / key agent fields
    config.science_agent.model = "science-test-model"
    config.coding_agent.model = "coding-test-model"
    config.overseer_agent.model = "overseer-test-model"

    # Feature flags / booleans
    config.enable_reflexion = False
    config.enable_debate = False

    # Paths
    config.cache_dir = tmp_path / "cache"
    config.data_dir = tmp_path / "data"

    # Persist to disk
    config.to_yaml(config_path)
    assert config_path.exists()

    # Load back from disk
    loaded = Config.from_yaml(config_path)

    # Verify key fields are preserved
    assert isinstance(loaded, Config)

    assert loaded.science_agent.model == config.science_agent.model
    assert loaded.coding_agent.model == config.coding_agent.model
    assert loaded.overseer_agent.model == config.overseer_agent.model

    assert loaded.enable_reflexion == config.enable_reflexion
    assert loaded.enable_debate == config.enable_debate

    # Paths should round-trip as Paths and preserve values
    assert isinstance(loaded.cache_dir, Path)
    assert isinstance(loaded.data_dir, Path)
    assert loaded.cache_dir == config.cache_dir
    assert loaded.data_dir == config.data_dir


def test_load_config_with_existing_file(tmp_path: Path):
    """load_config should respect an existing config file and preserve its schema."""
    config_path = tmp_path / "config.yaml"

    # Write an explicit config first
    original = Config()
    original.science_agent.model = "science-existing-model"
    original.enable_reflexion = False

    original.cache_dir = tmp_path / "cache_existing"
    original.data_dir = tmp_path / "data_existing"

    original.to_yaml(config_path)
    assert config_path.exists()

    # Now load using the helper
    loaded = load_config(config_path)

    assert isinstance(loaded, Config)

    assert loaded.science_agent.model == original.science_agent.model
    assert loaded.enable_reflexion == original.enable_reflexion

    assert loaded.cache_dir == original.cache_dir
    assert loaded.data_dir == original.data_dir


def test_load_config_creates_default_when_missing(tmp_path: Path):
    """load_config should create & persist a default config when none exists."""
    config_path = tmp_path / "config.yaml"
    assert not config_path.exists()

    # Call load_config on a missing file
    config = load_config(config_path)

    # A config should be returned and the file should now exist
    assert isinstance(config, Config)
    assert config_path.exists()

    # The on-disk config should match what load_config returned (round-trip)
    reloaded = Config.from_yaml(config_path)
    assert isinstance(reloaded, Config)

    # Compare a few representative fields to ensure persistence matches
    assert reloaded.science_agent.model == config.science_agent.model
    assert reloaded.enable_reflexion == config.enable_reflexion

    assert reloaded.cache_dir == config.cache_dir
    assert reloaded.data_dir == config.data_dir


def test_env_api_keys_are_loaded(monkeypatch: pytest.MonkeyPatch):
    """Config should read Anthropic, Gemini, and OpenAI API keys from environment."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")

    config = Config()

    assert config.anthropic_api_key == "test-anthropic-key"
    assert config.gemini_api_key == "test-gemini-key"
    assert config.openai_api_key == "test-openai-key"


def test_agent_model_overrides_from_yaml(tmp_path: Path):
    """YAML config should override default agent models."""
    config_path = tmp_path / "config.yaml"

    config_data = {
        "agents": {
            "science": {"model": "science-model-override"},
            "coding": {"model": "coding-model-override"},
            "overseer": {"model": "overseer-model-override"},
        }
    }

    config_path.write_text(yaml.safe_dump(config_data))

    # Load config from file
    config = Config.from_yaml(config_path)

    assert config.science_agent.model == "science-model-override"
    assert config.coding_agent.model == "coding-model-override"
    assert config.overseer_agent.model == "overseer-model-override"
