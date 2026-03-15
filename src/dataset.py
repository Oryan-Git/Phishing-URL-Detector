import sys
import os
import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.model_selection import train_test_split

# הוספת התיקייה הראשית (Phishing-URL-Detector) לרשימת החיפוש של פייתון
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
from src import config

def load_and_process_data():
    df = pd.read_csv(config.DATA_RAW_PATH)#load datat
    df["type"] = df["type"].map({'benign':0, 'phishing':1, 'defacement':1, 'malware':1}) #transfer to binary
    df['url_length'] = df['url'].apply(len) #Deleting rows with empty type
    df['url_length'] = df['url'].str.len()
    df.to_csv(config.DATA_PROCESSED_PATH, index= False) #the updat data

    return df 

if __name__ == "__main__": #for make process data again if we will need
    load_and_process_data()

class URLDataset(Dataset):
    def __init__(self,datafarm,tokenizer_name,max_len):
        self.df = datafarm.reset_index(drop=True)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.maxLenght = max_len
    def __len__(self):
        return(len(self.df))
    def __getitem__(self,url_index):
        url = self.df.loc[url_index,"url"]
        label = self.df.loc[url_index, "type"]
        encoding = self.tokenizer(
            url,
            padding="max_length",
            truncation=True,
            max_length=self.maxLenght,
            return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0), #With dimension reduction
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long)
        }
    
def create_data_loader(df, tokenizer_name, max_len, batch_size, test_size):
    df_train,df_test = train_test_split(df,test_size = test_size,random_state=42,stratify=df['type'])
    train_dataset = URLDataset(df_train,tokenizer_name,max_len)
    test_dataset = URLDataset(df_test,tokenizer_name,max_len)

    train_loader = DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
    test_loader = DataLoader(test_dataset,batch_size=batch_size)

    return train_loader,test_loader




    


