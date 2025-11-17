#!/usr/bin/env python3

import argparse
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction import FeatureHasher
from collections import Counter

from config import get_config

API_CATEGORY_MAP = { # 11 categories
    # --- file I/O ---
    'createfilea':         'file',
    'createfilew':         'file',
    'deletefilea':         'file',
    'findclose':           'file',
    'readfile':            'file',
    'writefile':           'file',
    'flushfilebuffers':    'file',
    'getfileattributesa':  'file',
    'setfileattributesa':  'file',
    'getfilesize':         'file',
    'closehandle':         'file',
    'fopen':               'file',
    'fclose':              'file',
    'fread':               'file',
    'fwrite':              'file',
    'fseek':               'file',
    'ftell':               'file',
    'fflush':              'file',
    'fgetc':               'file',
    'fgets':               'file',
    'fprintf':             'file',
    'fputc':               'file',
    'fputs':               'file',
    'rename':              'file',
    'unlink':              'file',
    '_read':               'file',
    '_write':              'file',
    '_unlink':             'file',
    '_stat':               'file',
    '_stati64':            'file',

    # --- networking ---
    'connect':             'network',
    'bind':                'network',
    'socket':              'network',
    'closesocket':         'network',
    'recv':                'network',
    'send':                'network',
    'getsockname':         'network',
    'getpeername':         'network',
    'setsockopt':          'network',
    'getsockopt':          'network',
    'ioctlsocket':         'network',
    'select':              'network',
    'gethostbyname':       'network',
    'htons':               'network',
    'ntohs':               'network',
    'wsastartup':          'network',
    'wsacleanup':          'network',
    'wsagetlasterror':     'network',
    'wsasetlasterror':     'network',

    # --- crypto ---
    'cryptacquirecontexta': 'crypto',
    'cryptcreatehash':      'crypto',
    'cryptdestroyhash':     'crypto',
    'cryptgethashparam':    'crypto',
    'crypthashdata':        'crypto',
    'cryptreleasecontext':  'crypto',

    # --- process & module ---
    'createprocessa':       'process',
    'exitprocess':          'process',
    'terminateprocess':     'process',
    'getcurrentprocess':    'process',
    'getcurrentprocessid':  'process',
    'getcurrentthread':     'process',
    'getcurrentthreadid':   'process',
    'gettickcount':         'process',
    'getlasterror':         'process',
    'queryperformancecounter':'process',
    'waitforsingleobject':  'process',
    'getmodulefilenamea':   'process',
    'getmodulefilenamew':   'process',
    'getmodulehandlea':     'process',
    'getmodulehandlew':     'process',
    'getprocaddress':       'process',

    # --- registry ---
    'regopenkeyexa':        'registry',
    'regqueryvalueexa':     'registry',
    'regclosekey':          'registry',

    # --- memory / allocation ---
    'malloc':               'memory',
    'calloc':               'memory',
    'free':                 'memory',
    'realloc':              'memory',
    'heapalloc':            'memory',
    'heapfree':             'memory',
    'heaprealloc':          'memory',
    'localalloc':           'memory',
    'localfree':            'memory',
    'virtualalloc':         'memory',
    'virtualfree':          'memory',
    'memcpy':               'memory',
    'memmove':              'memory',
    'memset':               'memory',
    'memcmp':               'memory',
    'memchr':               'memory',

    # --- threading & synchronization ---
    'createthread':         'thread',
    'beginthread':          'thread',
    'exit':                 'thread',
    'atexit':               'thread',
    'onexit':               'thread',
    'initializecriticalsection':'thread',
    'entercriticalsection':'thread',
    'leavecriticalsection':'thread',
    'deletecriticalsection':'thread',

    # --- timing & sleep ---
    'sleep':                'time',
    'sleepex':              'time',
    'time':                 'time',
    'gmtime':               'time',

    # --- environment & locale ---
    'getenv':               'environment',
    'expandenvironmentstringsa':'environment',
    'getenvironmentvariablea':'environment',
    'setlocale':            'environment',
    '_p__environ':          'environment',

    # --- UI & messaging ---
    'messageboxa':          'ui',
    'showwindow':           'ui',
    'shellexecuteexa':      'ui',
    'formatmessagea':       'ui',

    # --- sorting & qsort/rand/etc. ---
    'qsort':                'misc',
    'rand':                 'misc',
    'srand':                'misc',
    'signal':               'misc',
    'printf':               'misc',
    'sprintf':              'misc',
    'sscanf':               'misc',
    'puts':                 'misc',
    'putchar':              'misc',
}

def main(input_file: Path = None, output_file: Path = None):
    """
    Refactor import features by grouping them into categories.
    
    Args:
        input_file: Path to input parquet file with imp_ features
        output_file: Path to save output parquet file
    """
    cfg = get_config()
    
    if input_file is None:
        input_file = cfg.get_path("paths.datasets.bitdefender.features_file")
    else:
        input_file = Path(input_file)

    if output_file is None:
        output_file = Path(f"imports_refactored_{input_file.name}")
    else:
        output_file = Path(output_file)
    
    df = pd.read_parquet(input_file)
    print(f"Loaded {len(df)} samples, {df.shape[1]} features")

    imp_cols = [c for c in df.columns if c.startswith("imp_")]
    print(f"[refactor] Found {len(imp_cols)} imp_ columns -> reconstructing lists…")

    import_lists = []
    for row in df[imp_cols].itertuples(index=False):
        names = []
        for col_name, cnt in zip(imp_cols, row):
            if cnt > 0:
                # strip prefix
                func = col_name[len("imp_"):].lower()
                # repeat by count
                names.extend([func] * int(cnt))
        import_lists.append(names)

    # -- 128D hashed BOW over import_names --
    hasher = FeatureHasher(n_features=128, input_type='string')
    # make sure every row has a list
    X_hash = hasher.transform(import_lists).toarray()
    hash_cols = [f"imp_hash_{i}" for i in range(X_hash.shape[1])]
    df_hash = pd.DataFrame(X_hash, columns=hash_cols, index=df.index)
    print(f"Built {len(hash_cols)}-dim hashed import BOW")

    # -- small set of API-category counts --
    cat_counters = []
    for names in import_lists:
        ctr = Counter()
        for fn in names:
            cat = API_CATEGORY_MAP.get(fn, "misc")
            ctr[cat] += 1
        cat_counters.append(ctr)

    all_cats = sorted({cat for ctr in cat_counters for cat in ctr})
    cat_cols = [f"imp_cat_{c}" for c in all_cats]
    df_cat = pd.DataFrame(
        [
            {f"imp_cat_{c}": ctr.get(c, 0) for c in all_cats}
            for ctr in cat_counters
        ],
        columns=cat_cols,
        index=df.index
    )
    print(f"[refactor] Built category counts -> {len(cat_cols)} columns: {all_cats}")

    # -- drop the old list/string columns and concat new ones --
    df = df.drop(columns=imp_cols)
    df = pd.concat([df, df_hash, df_cat], axis=1)
    print(f"[refactor] Final shape: {df.shape}")

    # -- write out --
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_file)
    print(f"Wrote to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Refactor import features into categories")
    parser.add_argument(
        "--input",
        type=str,
        help="Input parquet file path"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output parquet file path"
    )
    
    args = parser.parse_args()
    
    input_file = Path(args.input) if args.input else None
    output_file = Path(args.output) if args.output else None
    
    main(input_file=input_file, output_file=output_file)
