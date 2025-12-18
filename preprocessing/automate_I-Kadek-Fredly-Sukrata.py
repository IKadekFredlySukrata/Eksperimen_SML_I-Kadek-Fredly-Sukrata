import pandas as pd
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

def preprocess_wine_data(raw_path: str, save_path: str = None) -> pd.DataFrame: # type: ignore
    # Data Acquisition
    columns = ["Class", "Alcohol", "Malic_Acid", "Ash", "Alcalinity_of_Ash", 
               "Magnesium", "Total_Phenols", "Flavanoids", "Nonflavanoid_Phenols", 
               "Proanthocyanins", "Color_Intensity", "Hue", "Density_Ratio", "Proline"]
    
    dataset = pd.read_csv(raw_path, header=None, names=columns)
    
    # Data Preprocessing
    ## Outlier
    def cap_outliers_iqr(df, columns=None, factor=1.5):
        df_capped = df.copy()
        if columns is None:
            columns = df.select_dtypes(include="number").columns
        for col in columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - factor * IQR
            upper = Q3 + factor * IQR
            df_capped[col] = df[col].clip(lower=lower, upper=upper)
        return df_capped
    
    dataset = cap_outliers_iqr(dataset)
    
    ## Scaling
    features = dataset.drop("Class", axis=1)
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    dataset_scaled = pd.DataFrame(features_scaled, columns=features.columns)
    dataset_scaled["Class"] = dataset["Class"].values
    
    ## Class Balancing
    X = dataset_scaled.drop("Class", axis=1)
    y = dataset_scaled["Class"]
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X, y) # type: ignore
    
    dataset_final = pd.DataFrame(X_res, columns=X.columns)
    dataset_final["Class"] = y_res
    
    ## Dataset Exporting
    if save_path:
        dataset_final.to_csv(save_path, index=False)
        print(f"Data preprocessing selesai, disimpan di {save_path}")
    
    return dataset_final


if __name__ == "__main__":
    # Ganti Path raw_file dan output_file sesuai dengan kondisi path kalian
    raw_file = "/home/fredly/SMSML_I-Kadek-Fredly-Sukrata/Eksperimen_SML_I-Kadek-Fredly-Sukrata/wine_raw"
    output_file = "Eksperimen_SML_I-Kadek-Fredly-Sukrata/preprocessing/wine_preprocessing.csv"
    
    df_ready = preprocess_wine_data(raw_file, save_path=output_file)
    print("Shape akhir:", df_ready.shape)
    print(df_ready.head())