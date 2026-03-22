FROM python:3.13-slim

RUN apt-get update && apt-get install -y wget

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY download.sh combine_features.py select_features.py predict.py pipeline.sh .
RUN chmod +x download.sh
RUN chmod +x pipeline.sh

CMD ["./pipeline.sh"]
