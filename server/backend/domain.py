import math
from typing import Literal
from pydantic import BaseModel, Field, model_validator

Category = Literal['Produce', 'Dairy & eggs', 'Bakery', 'Pantry', 'Meat & fish', 'Frozen', 'Other']

class Product(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    category: Category = 'Other'
    price: float | None = Field(default=None, gt=0, le=10000, allow_inf_nan=False)
    original_price: float | None = Field(default=None, gt=0, le=10000, allow_inf_nan=False)
    currency: str = Field(default='CAD', pattern=r'^[A-Z]{3}$')
    unit: str = Field(default='each', max_length=60)
    label_text: str = Field(default='', max_length=500)
    confidence: float = Field(default=0, ge=0, le=1)
    product_box: list[float] | None = None
    price_box: list[float] | None = None
    product_boxes: list[list[float]] = Field(default_factory=list, max_length=200)

    @model_validator(mode='after')
    def check_boxes(self):
        for field in ['product_box', 'price_box']:
            box = getattr(self, field)
            if box is not None and (len(box) != 4 or any(not math.isfinite(x) or x < 0 or x > 1000 for x in box) or box[2] <= box[0] or box[3] <= box[1]):
                setattr(self, field, None)
        if self.price is not None and self.original_price is not None and self.original_price <= self.price:
            self.original_price = None
        self.product_boxes = [b for b in self.product_boxes if len(b)==4 and all(math.isfinite(x) and 0<=x<=1000 for x in b) and b[2]>b[0] and b[3]>b[1]]
        self.name = self.name.strip()
        if not self.name:
            raise ValueError('Product name is required')
        return self

    def public(self):
        d = self.model_dump()
        d['discount_percent'] = round(100 * (1 - self.price / self.original_price)) if self.price and self.original_price else None
        return d
