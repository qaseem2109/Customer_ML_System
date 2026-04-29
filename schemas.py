from pydantic import BaseModel

class CustomerData(BaseModel):
    Income: float
    Age: int
    Tenure: int
    NumWebPurchases: int
    NumCatalogPurchases: int
    NumStorePurchases: int
    Education: str
    Marital_Status: str