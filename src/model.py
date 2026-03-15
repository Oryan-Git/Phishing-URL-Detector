from transformers import AutoModelForSequenceClassification


def get_model(model_name,num_labels):
    #In my project the model will be "distilled-base-uncased with two labels"
    model = AutoModelForSequenceClassification.from_pretrained(model_name,num_labels=num_labels)
    return model
