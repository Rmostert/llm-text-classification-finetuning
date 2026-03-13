# Fine tuning a LLM model for text classification in AWS Trainium


## Background 
In this project, I will be using AWS Tranium to fine tune a text classification model.

AWS Trainium is a high-performance, custom-built AI chip designed by Amazon Web Services (AWS) specifically for training large-scale machine learning models.

While most AI training traditionally happens on NVIDIA GPUs, AWS developed Trainium to provide a more cost-effective and energy-efficient alternative. It is part of the AWS "custom silicon" family, which also includes Inferentia (optimized for running/inference) and Graviton (general-purpose CPUs).

I'll be using the UCI news aggregator [dataset](https://archive.ics.uci.edu/dataset/359/news+aggregator) to train a text classification model - classifying news article headlines into the following categories:

* 'b': 'Business'
* 'e': 'Entertainment'
* 'm': 'Health'
* 't': 'Technology'

I'll be using the DistilBERT [model](https://huggingface.co/distilbert/distilbert-base-uncased) for fine-tuning. DistilBERT is a lightweight version of BERT, designed for faster training and inference while maintaining high performance in NLP tasks.

DistilBERT, a distilled version of the BERT language model, has gained popularity due to its efficiency and performance in various natural language processing (NLP) tasks. It retains much of BERT's capabilities while significantly reducing the number of parameters, making it faster and more resource-friendly. This is particularly important for developers working with limited computational resources or deploying models on edge devices.

DistilBERT is significantly faster than BERT, both in terms of training and inference. It has 40% fewer parameters than BERT, which results in faster training times and reduced memory requirements. In terms of inference speed, DistilBERT can be up to 60% faster than BERT, depending on the specific task and hardware used.

## Setup

For training I used the following EC2 setup:

Instance: trn1.2xlarge
Region: us-east-1
Amazon Machine Image: Hugging Face Neuron Deep Learning AMI (Ubuntu 22.04)

If you want to to read (and write) your datasets and models from a S3 bucket, you also need to assign an IAM role with S3 read and write permission to you EC2 instance. 
You also need to istal one library for reading files form a S3 bucket with the read_csv Pandas function
`pip install s3fs`

Running this training job is as easy as chaning the parameters in the run-training-job.bash file and executing the training job by running `bash run-training-job.bash` script

## Results

	"summary/tokens_per_sec_avg": 4925.829351492249,
    "summary/total_steps": 21121,
    "summary/total_tokens_processed": 6758720,
    "summary/mfu_avg": 1.9299646033611804,
    "summary/efficiency_avg": 89.06,
    "summary/forward_time_percent_avg": 34.72,
    "summary/backward_time_percent_avg": 18.73,
    "summary/optimizer_time_percent_avg": 35.61,
    "summary/overhead_time_percent_avg": 10.94