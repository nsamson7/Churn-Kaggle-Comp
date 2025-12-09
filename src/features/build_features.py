

# Future feature engineering functions will be added here.
def feature_engineering(df):
    # Some feature engineering to add more features to use for cross validation to search for the best features
   # for the highest accuracy possible
   df['Gender_Female'] = (df['Gender'] == 'Female').astype(int)
   df['Spend_per_month'] = df['Total Spend'] / (df['Tenure'] + 1)
   df['Usage_per_month'] = df['Usage Frequency'] / (df['Tenure'] + 1)
   df['Support_per_month'] = df['Support Calls'] / (df['Tenure'] + 1)
   
   df['Low_Usage'] = (df['Usage Frequency'] < 15).astype(int)
   df['Many_Support_Calls'] = (df['Support Calls'] >= 3).astype(int)
   df['New_Customer'] = (df['Tenure'] < 12).astype(int)
   df['Old_User'] = (df['Age'] >= 55).astype(int)
   return df


