from optimum.neuron import NeuronTrainer as Trainer
from optimum.neuron import NeuronTrainingArguments as TrainingArguments
from huggingface_hub import login
from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed
from datasets import load_dataset, load_from_disk
import random
import sys
import argparse
import os
import evaluate
import numpy as np
import pandas as pd
import boto3
import json


def parse_args():

    parser = argparse.ArgumentParser()

    # hyperparameters sent by the client are passed as command-line arguments to the script.
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--warmup_steps", type=int, default=500)
    parser.add_argument("--model_name", type=str)
    parser.add_argument("--learning_rate", type=float, default=5e-5)

    # Data, model, and output directories
    parser.add_argument("--preprocess_data", action="store_true",help="Run preprocessing" )
    parser.add_argument("--output_data_dir", type=str, default="results")
    parser.add_argument("--save_dataset_path", type=str, default="data",help="Location where processed (tokenised) data should be saved")
    parser.add_argument("--dataset", type=str, default=".",help="Training dataset location")
    parser.add_argument("--per_device_train_batch_size",type=int,default=16,help="Batch size to use for training.")
    parser.add_argument("--per_device_eval_batch_size",type=int,default=8,help="Batch size to use for validation.")
    parser.add_argument("--max_steps", type=int, default=-1, help="Number of steps to train for.")
    parser.add_argument("--seed", type=int, default=42, help="Seed to use for training.")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--train_max_length",type=int,default=20,help="Maximum length of tokens to be used for training.")

    parser.add_argument("--output_dir",type=str,default=None,help="Directory for saving model checkpoints")
    args, _ = parser.parse_known_args()

    return args


def compute_metrics(eval_pred):

    metric = evaluate.load("f1")

    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return metric.compute(predictions=predictions, references=labels, average="weighted")


def data_processing(args):

    # load dataset
    field_names= ['ID','TITLE','URL','PUBLISHER','CATEGORY','STORY','HOSTNAME','TIMESTAMP']
    dataset = pd.read_csv(args.dataset,sep='\t',names= field_names)


    dataset = dataset[['TITLE','CATEGORY']]

    my_dict = {'b':'Business',
               'e':'Entertainment',
               'm':'Health',
               't': 'Technology'
    }

    dataset['CATEGORY'] = dataset['CATEGORY'].apply(lambda x: my_dict[x])

    dataset.rename(columns={'TITLE': 'text', 'CATEGORY':'label'}).to_csv('newscorpora.csv',index=False)


    training_full = load_dataset('csv', data_files='newscorpora.csv')
    training_full = training_full['train'].class_encode_column("label")

    training_test = training_full.train_test_split(train_size=0.8,seed=args.seed)
    training_test = training_test.with_format("torch")

    training_test["train"].save_to_disk(os.path.join(args.save_dataset_path,"train"))
    training_test["test"].save_to_disk(os.path.join(args.save_dataset_path,"eval"))

    # Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def tokenize(batch):
        return tokenizer(batch['text'], padding='max_length', max_length=args.train_max_length,truncation=True,return_tensors="pt")

    tokenized_dataset= training_test.map(tokenize, batched=True,remove_columns=["text"])

    tokenized_dataset["train"].save_to_disk(os.path.join(args.save_dataset_path,"tokenized/train"))
    tokenized_dataset["test"].save_to_disk(os.path.join(args.save_dataset_path,"tokenized/eval"))



def training(args):

    client = boto3.client("secretsmanager")

    secret = client.get_secret_value(SecretId="huggingface-token")
    token = json.loads(secret["SecretString"])["HF_TOKEN"]

    login(token)

    set_seed(args.seed)

    # Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model_id = args.model_name

    train_dataset = load_from_disk(os.path.join(args.save_dataset_path, "tokenized/train"))
    eval_dataset = load_from_disk(os.path.join(args.save_dataset_path, "tokenized/eval"))


    # Prepare model labels - useful for inference
    class_label_feature = train_dataset.features["label"]
    num_labels = class_label_feature.num_classes
    label2id, id2label = dict(), dict()
    for i, label in enumerate(class_label_feature.names):
        label2id[label] = str(i)
        id2label[str(i)] = label
     
    # Download the model from huggingface.co/models
    model = AutoModelForSequenceClassification.from_pretrained(
    args.model_name, num_labels=num_labels, label2id=label2id, id2label=id2label
)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        do_train=True,
        max_steps=args.max_steps,  
        bf16=args.bf16, 
        # logging & evaluation strategies
        logging_dir=f"{output_dir}/logs",
        logging_strategy="steps",
        logging_steps=500,
        save_strategy="steps",
        save_steps=500,  
        save_total_limit=2,
        report_to="tensorboard"
)

    # Create a Trainer instance
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer

    )
    # Train the model
    train_result = trainer.train()


def main():
    args = parse_args()
    if args.preprocess_data:
        data_processing(args)
    training(args)

if __name__ == "__main__":

    main()





