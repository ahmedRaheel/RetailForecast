from dataset import RetailDataset
from model import create_model
from model_manager import ModelManager

def train():
    dataset = RetailDataset(
       "data/retail_store_inventory.csv"
      )
    
    input_size = dataset.X.shape[2]
    model = create_model(input_size)

    model.fit(dataset.X,  dataset.y,  epochs = 20, validation_split=0.2)

    ModelManager.save_model(model)
    ModelManager.save_preprocessor(dataset.preprocessor)

if __name__ == "__main__":
    train()
