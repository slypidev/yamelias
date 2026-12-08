import pandas as pd


def balance_dataset(
        df: pd.DataFrame,
        label_column: str,
        elements: int,
        random_state: int,
):
    """Balances a DataFrame by undersampling labels to a target count.

    Distributes the target element count across labels. Labels with fewer
    samples than their quota redistribute their excess to other labels. The
    final dataset is shuffled. If less than elements is available, returns the available.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataset.
    label_column : str
        Column used for grouping and stratified sampling.
    elements : int
        Target total number of samples across all labels.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Balanced and shuffled dataset.
    """
    groups = {label: grp for label, grp in df.groupby(label_column)}
    labels = list(groups.keys())
    quota = {label: elements // len(labels) for label in
             labels}  # This will be used to give more space to labels with more elements if there are others with fewer items

    changed = True
    while changed:
        changed = False
        deficit = 0
        uncapped = []

        for label in labels:
            available = len(groups[label])
            if available < quota[label]:
                deficit += quota[label] - available
                quota[label] = available
                changed = True
            else:
                uncapped.append(label)

        if deficit > 0 and uncapped:
            extra_per = deficit // len(uncapped)
            remains = deficit % len(uncapped)
            for i, label in enumerate(uncapped):
                quota[label] += extra_per + (1 if i < remains else 0)

    balanced_dataset = pd.concat(
        [
            groups[label].sample(n=quota[label], random_state=random_state) for label in labels
        ]
    )
    return balanced_dataset.sample(frac=1, random_state=random_state).reset_index(drop=True)
