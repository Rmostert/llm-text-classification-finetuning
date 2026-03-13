import argparse
from optimum.neuron import NeuronModelForSequenceClassification
from transformers import AutoTokenizer


def parse_args():

    parser = argparse.ArgumentParser()

    # hyperparameters sent by the client are passed as command-line arguments to the script.
    parser.add_argument("--model_id", type=str,default='Riaan85/news-classification-model')
    parser.add_argument("--sequence_length", type=int, default=20)
    parser.add_argument("--save_directory", type=str,default='Riaan85/news-classification-model-neuron')

    args, _ = parser.parse_known_args()

    return args


def compile_model(args):

	# # configs for compiling model
	input_shapes = {
		"sequence_length": args.sequence_length, 
		"batch_size": 1 
		}
	 
	model = NeuronModelForSequenceClassification.from_pretrained(args.model_id, export=True, **input_shapes)
	
	 
	# # Save locally or upload to the HuggingFace Hub
	model.save_pretrained('tmp')
	model.push_to_hub('tmp',args.save_directory)
	

if __name__ == "__main__":
	args = parse_args()
	compile_model(args)