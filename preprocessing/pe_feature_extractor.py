import re

import numpy as np
import pefile
from scipy.stats import entropy
from sklearn.base import BaseEstimator, TransformerMixin

try:
    from capstone import Cs, CS_ARCH_X86, CS_MODE_32, CS_MODE_64

    CAPSTONE_AVAILABLE = True
except ImportError:
    CAPSTONE_AVAILABLE = False


def _compile_patterns():
    patterns = {}
    patterns['url'] = re.compile(r"https?://[\w\.-]+(?:/\S*)?", re.IGNORECASE)
    patterns['path'] = re.compile(r"[A-Za-z]:\\\\[^\s]+")
    patterns['ip'] = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
    return patterns


class PEFeatureExtractor(BaseEstimator, TransformerMixin):
    def __init__(self, max_bytes=2048):
        self.max_bytes = max_bytes
        base_keys = [ # 27 features
            # PE header
            "machine", "characteristics", "entrypoint", "subsystem",
            "dll_characteristics", "magic", "sizeof_code", "sizeof_headers",
            # sections
            "num_sections", "avg_section_entropy", "max_section_entropy",
            "avg_section_size", "min_section_size", "max_section_size",
            # imports/exports
            "import_dll_count", "import_func_count", "num_exports", "export_func_count",
            # byte stats
            "file_entropy", "null_byte_ratio", "non_ascii_ratio", "unique_byte_count",
            # strings
            "string_count", "avg_string_length", "url_count", "path_count", "ip_count",
        ]
        opcode_list = ["mov", "push", "pop", "call", "jmp", "cmp", "xor", "add", "sub"] # 9 features
        opcode_keys = [f"opcode_{o}_freq" for o in opcode_list]
        self.numeric_keys = base_keys + opcode_keys
        self._patterns = _compile_patterns()

    def fit(self, X, y=None):
        return self

    def _get_entropy(self, data: bytes) -> float:
        if not data: return 0.0
        p = np.bincount(list(data), minlength=256) / len(data)
        return float(entropy(p, base=2))

    def _extract_one(self, path: str):
        feats = dict.fromkeys(self.numeric_keys, 0.0)
        import_names = []

        # read bytes
        try:
            with open(path, 'rb') as f:
                raw = f.read(self.max_bytes)
                full = raw if len(raw) < self.max_bytes else raw + f.read()
        except:
            raw = full = b''

        # byte‐level
        if raw:
            feats['file_entropy'] = self._get_entropy(raw)
            feats['null_byte_ratio'] = raw.count(0) / len(raw)
            feats['non_ascii_ratio'] = sum(b > 127 for b in raw) / len(raw)
            feats['unique_byte_count'] = len(set(raw))

        # strings
        strs = re.findall(rb"[ -~]{4,}", full)
        decoded = [s.decode('ascii', 'ignore') for s in strs]
        if decoded:
            L = [len(s) for s in decoded]
            feats['string_count'] = len(decoded)
            feats['avg_string_length'] = float(np.mean(L))
            feats['url_count'] = sum(bool(self._patterns['url'].search(s)) for s in decoded)
            feats['path_count'] = sum(bool(self._patterns['path'].search(s)) for s in decoded)
            feats['ip_count'] = sum(bool(self._patterns['ip'].search(s)) for s in decoded)

        # PE header + imports/exports
        try:
            pe = pefile.PE(path, fast_load=True)
            pe.parse_data_directories(directories=[
                pefile.DIRECTORY_ENTRY['IMAGE_DIRECTORY_ENTRY_IMPORT'],
                pefile.DIRECTORY_ENTRY['IMAGE_DIRECTORY_ENTRY_EXPORT']
            ])
            # header
            feats['machine'] = pe.FILE_HEADER.Machine
            feats['characteristics'] = pe.FILE_HEADER.Characteristics
            feats['entrypoint'] = pe.OPTIONAL_HEADER.AddressOfEntryPoint
            feats['subsystem'] = pe.OPTIONAL_HEADER.Subsystem
            feats['dll_characteristics'] = pe.OPTIONAL_HEADER.DllCharacteristics
            feats['magic'] = pe.OPTIONAL_HEADER.Magic
            feats['sizeof_code'] = pe.OPTIONAL_HEADER.SizeOfCode
            feats['sizeof_headers'] = pe.OPTIONAL_HEADER.SizeOfHeaders

            # sections
            sizes, ents = [], []
            for sec in pe.sections:
                d = sec.get_data()
                sizes.append(sec.SizeOfRawData)
                ents.append(self._get_entropy(d))
            if sizes:
                feats['num_sections'] = len(sizes)
                feats['avg_section_size'] = float(np.mean(sizes))
                feats['min_section_size'] = float(np.min(sizes))
                feats['max_section_size'] = float(np.max(sizes))
            if ents:
                feats['avg_section_entropy'] = float(np.mean(ents))
                feats['max_section_entropy'] = float(np.max(ents))

            # imports
            if hasattr(pe, 'DIRECTORY_ENTRY_IMPORT'):
                dlls = pe.DIRECTORY_ENTRY_IMPORT
                feats['import_dll_count'] = len(dlls)
                cnt = 0
                for dll in dlls:
                    for imp in dll.imports:
                        if imp.name:
                            try:
                                import_names.append(imp.name.decode('utf-8', 'ignore'))
                                cnt += 1
                            except Exception as e:
                                print(f"Error decoding import name: {e}")
                feats['import_func_count'] = cnt

            # exports
            if hasattr(pe, 'DIRECTORY_ENTRY_EXPORT') and pe.DIRECTORY_ENTRY_EXPORT:
                exports = pe.DIRECTORY_ENTRY_EXPORT.symbols or []
                feats['num_exports'] = 1
                feats['export_func_count'] = len(exports)

            # opcode frequencies
            if CAPSTONE_AVAILABLE:
                text = next((s for s in pe.sections if s.Name.rstrip(b'\x00') == b'.text'), None)
                if text:
                    code = text.get_data()[:self.max_bytes]
                    mode = CS_MODE_64 if pe.OPTIONAL_HEADER.Magic == 0x20b else CS_MODE_32
                    md = Cs(CS_ARCH_X86, mode)
                    insns = [i.mnemonic for i in md.disasm(code, pe.OPTIONAL_HEADER.ImageBase)]
                    tot = len(insns)
                    for op in ["mov", "push", "pop", "call", "jmp", "cmp", "xor", "add", "sub"]:
                        if tot:
                            feats[f"opcode_{op}_freq"] = insns.count(op) / tot
        except Exception as e:
            print(f"Error processing PE file {path}: {e}")

        # print(f'{path} has {import_names} and {feats["import_func_count"]} functions')
        return feats, import_names