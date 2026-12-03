import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def load_and_process_data(file_path):
    # Load the CSV file
    df = pd.read_csv(file_path)

    # Drop the first unnamed column if necessary
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])

    # Set the feature column as the index
    df.set_index('feature', inplace=True)

    # Replace 0 values with NaN to ignore them in the heatmap
    df.replace(0, float('nan'), inplace=True)
    
    return df

def create_heatmap(df):
    # Transpose the dataframe to rotate the heatmap
    df_transposed = df.transpose()

    # Create a rotated heatmap suitable for an academic journal
    plt.figure(figsize=(12, 14))
    sns.set(style="whitegrid")  # Set style

    # Custom color map to better visualize p-values
    cmap = sns.color_palette("YlGnBu", as_cmap=True)

    heatmap = sns.heatmap(df_transposed, annot=True, cmap=cmap, cbar=True, linewidths=.5, linecolor='black', 
                          annot_kws={"size": 10}, fmt='.3f', mask=df_transposed.isna(), vmin=0, vmax=0.05)

    # Customize labels and title
    heatmap.set_title('P-values for Significant Features at Each Step', fontsize=16)
    heatmap.set_xlabel('Features', fontsize=12)
    heatmap.set_ylabel('Steps', fontsize=12)
    heatmap.set_xticklabels(heatmap.get_xticklabels(), rotation=45, horizontalalignment='right', fontsize=10)
    heatmap.set_yticklabels(heatmap.get_yticklabels(), rotation=0, fontsize=10)

    # Show the plot
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    file_path = 'significant_features.csv'  # Update with the correct path to your CSV file
    df = load_and_process_data(file_path)
    create_heatmap(df)
