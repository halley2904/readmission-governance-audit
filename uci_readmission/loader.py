# uci_readmission/loader.py
import logging, os
import pandas as pd
import numpy as np
from pydantic import BaseModel, Field, field_validator, ValidationError
from typing import Optional

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger('UCIReadmission.Loader')

RAW_PATH       = 'D:/UCI-readmission/diabetic_data.csv'
PROCESSED_DIR  = 'D:/UCI-readmission/data/processed'
OUTPUT_PARQUET = 'D:/UCI-readmission/data/processed/readmission_v1.parquet'

class ReadmissionRecord(BaseModel):
    encounter_id      : str
    patient_nbr       : str
    race              : str
    gender            : str
    age               : str
    time_in_hospital  : int
    num_lab_procedures: int
    num_procedures    : int
    num_medications   : int
    number_outpatient : int
    number_emergency  : int
    number_inpatient  : int
    number_diagnoses  : int
    A1Cresult         : str
    insulin           : str
    diabetesMed       : str
    change            : str
    early_readmission : int

    @field_validator('early_readmission')
    @classmethod
    def binary_only(cls, v):
        if v not in (0, 1):
            raise ValueError(f'must be 0 or 1, got {v}')
        return v

    @field_validator('time_in_hospital')
    @classmethod
    def plausible_stay(cls, v):
        if not (1 <= v <= 14):
            raise ValueError(f'time_in_hospital {v} out of range')
        return v

def normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Replace '?' with NaN
    df = df.replace('?', pd.NA)
    # Clean sensitive features
    df['race']   = df['race'].fillna('Unknown')
    df['gender'] = df['gender'].replace({'Unknown/Invalid': 'Unknown'}).fillna('Unknown')
    # Drop high-missing and proxy columns
    df = df.drop(columns=['weight', 'payer_code', 'medical_specialty'], errors='ignore')
    # Drop columns never used as features
    df = df.drop(columns=['diag_1','diag_2','diag_3'], errors='ignore')
    # Create binary target
    df['early_readmission'] = (df['readmitted'] == '<30').astype(int)
    df = df.drop(columns=['readmitted'])
    # Ensure numeric types
    num_cols = ['time_in_hospital','num_lab_procedures','num_procedures',
                'num_medications','number_outpatient','number_emergency',
                'number_inpatient','number_diagnoses']
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0).astype(int)

    # Fill categorical NAs
    for c in ['A1Cresult','insulin','diabetesMed','change']:
        df[c] = df[c].fillna('None')
    # String IDs
    df['encounter_id'] = df['encounter_id'].astype(str)
    df['patient_nbr']  = df['patient_nbr'].astype(str)
    return df

def validate(df: pd.DataFrame):
    records, errors = [], []
    for idx, row in enumerate(df.to_dict('records')):
        try:
            rec = ReadmissionRecord(**row)
            records.append(rec.model_dump())
        except ValidationError as e:
            errors.append({'row': idx, 'error': str(e)})
    logger.info(f'Valid: {len(records):,}  |  Errors: {len(errors):,}')
    return records, errors

def load_and_save():
    logger.info(f'Reading {RAW_PATH}')
    df = pd.read_csv(RAW_PATH, low_memory=False)
    logger.info(f'Raw shape: {df.shape}')
    df = normalize(df)
    records, errors = validate(df)
    df_clean = pd.DataFrame(records)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    df_clean.to_parquet(OUTPUT_PARQUET, index=False)
    logger.info(f'Saved {len(df_clean):,} records → {OUTPUT_PARQUET}')
    # Summary report
    print('='*60)
    print('  UCI Readmission Loader Report')
    print('='*60)
    print(f'  Total records         : {len(df_clean):,}')
    print(f'  Validation errors     : {len(errors):,}')
    print(f'  Unique patients       : {df_clean.patient_nbr.nunique():,}')
    print(f'  Early readmission rate: {df_clean.early_readmission.mean()*100:.1f}%')
    print(f'  Race distribution     : {df_clean.race.value_counts().to_dict()}')
    print(f'  Gender split          : {df_clean.gender.value_counts().to_dict()}')
    print('='*60)
    return df_clean

if __name__ == '__main__':
    load_and_save()
