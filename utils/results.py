'''Results visualisation and analysis tools'''

from typing import List, Dict

def _structure_ek_fac_results(scores, dataset, batch_sizes) -> List[Dict]: 
    '''Scores should be of [1, 2N] with each batch being every 2*Batch size, 
    for any chosen pair i (i mod 2*batch_size < batch_size ) its pair is at i + batch_size
    dataset - original dataset
    Returns array of dicts for each pair with scores'''

    n=NotImplemented

    results_dict_arr = []

    for j in range(n):
        i = (j*2 // batch_sizes*2)*batch_sizes*2 + j % batch_sizes
        # maps j of pair index to results dataset
        chosen = scores[0][i]
        rej = scores[0][i + batch_sizes]

        chosen_ex = dataset[j]['chosen']
        rej_ex = dataset[j]['rejected']
        prompt = dataset[j]['prompt']

        results_dict_arr.append({
            'score':NotImplemented,
            'chosen_score':chosen,
            'rej_score':rej,
            'prompt':prompt,
            'chosen':chosen_ex,
            'rej':rej_ex
        })

    return results_dict_arr
