"""Explicit training entry point: python -m src.train"""
from .pipelines import train_release
if __name__ == '__main__':
    print(train_release())
