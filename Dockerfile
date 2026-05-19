FROM python:3.10-slim

RUN pip install --no-cache-dir \
    papermill nbformat nbconvert \
    numpy pandas scikit-learn \
    matplotlib seaborn

ENV PYTHONHASHSEED=0
WORKDIR /workspace