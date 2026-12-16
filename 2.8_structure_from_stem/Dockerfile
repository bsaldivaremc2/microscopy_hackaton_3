FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime
WORKDIR /app
RUN pip install --no-cache-dir timm pandas pyarrow pillow pymatgen jarvis-tools huggingface_hub matplotlib
COPY *.py run.sh ./
ENV STEM_DATA=/data
CMD ["bash", "run.sh"]
