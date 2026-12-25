"""Seed versioned Movie Critic prompts into Langfuse."""

from __future__ import annotations

from dotenv import load_dotenv

from prompt_manager import PromptManager


def main() -> None:
    load_dotenv()
    manager = PromptManager()
    result = manager.seed_versions()
    print(f"Seeded Langfuse prompt {result['name']!r}:")
    for item in result["seeded_versions"]:
        print(f"  - version={item['version']} labels={item['labels']}")


if __name__ == "__main__":
    main()
