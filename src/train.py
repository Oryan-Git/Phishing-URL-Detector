import torch
from sklearn.metrics import recall_score, precision_score, f1_score
from torch.optim import AdamW
import torch.nn as nn
from src.dataset import create_data_loader, load_and_process_data
from src.model import get_model
from tqdm import tqdm

def train():
    df = load_and_process_data()
    BATCH_SIZE = 32
    EPOCHS = 3
    LEARNING_RATE = 2e-5
    train_loader, test_loader = create_data_loader( df,  tokenizer_name='distilbert-base-uncased', max_len=256, batch_size=BATCH_SIZE)
    model = get_model("distilbert-base-uncased", 2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") #If you have a GPU, use it instead of the CPU for speed.
    model.to(device)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    model.train()
    for epoch in range(EPOCHS):
        total_loss=0
        correct=0
        total_samples=0
        all_predictions = []
        all_labels = []
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            outputs = model(input_ids = input_ids,attention_mask=attention_mask,labels = labels)
            loss = outputs.loss
            loss.backward() #Calculate the correction
            optimizer.step() #Updating the weights
            optimizer.zero_grad() #Deleting gradients from the previous round

            total_loss += loss.item()
            logits = outputs.logits #For each URL there will be a score for each class
            predictions = torch.argmax(logits, dim=1)
            all_predictions.extend(predictions.cpu().numpy()) #The .CPU takes the data from the GPU to put into the list
            all_labels.extend(labels.cpu().numpy())
            correct += (predictions== labels).sum().item()
            total_samples += labels.size(0)
            
        avg_loss = total_loss / len(train_loader)
        epoch_accuracy = 100* correct/total_samples
        recall = recall_score(all_labels, all_predictions)
        precision = precision_score(all_labels, all_predictions)
        f1 = f1_score(all_labels, all_predictions) #Combining recall and precision into one number
        print(f"Epoch number {epoch} out of {EPOCHS}: Average loss {avg_loss:.4f} , Accuracy {epoch_accuracy:.4f}") #To know if the model has improved
        print(f"Epoch number {epoch} out of {EPOCHS}: Recall {recall:.4f}, Precision {precision:.4f}, F1-Score {f1:.4f}")
    torch.save(model.state_dict(),"phishing_url_model")
    print("Training complete")

if __name__ == "__main__":
    print("starting the training process")
    train()
   
