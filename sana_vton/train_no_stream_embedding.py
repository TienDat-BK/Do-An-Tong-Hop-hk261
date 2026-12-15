"""Train SANA VTON with the stream embedding addition disabled."""

from .train import main


if __name__ == "__main__":
    main(disable_stream_embedding=True)
