#pip install s3fs
torchrun --nproc_per_node=2 train.py \
 --model_name distilbert-base-uncased \
 --lr 5e-5 \
 --per_device_train_batch_size 8 \
 --bf16  \
 --epochs 1  \
 --dataset  's3://sagemaker-eu-central-1-910119346557/news-article-classification/datasets/newsCorpora.csv' \
 --save_dataset_path "s3://sagemaker-eu-central-1-910119346557/news-article-classification/datasets/" \
 --repository_id "Riaan85/news-classification-model"
