# Short descriptive names shown in the UI. The raw column name is always appended in round
# brackets by feature_label(), e.g. "Source-to-Destination TTL (sttl)".
FEATURE_NAME = {
    "proto": "Transport Protocol", "service": "Application Service", "state": "Connection State",
    "dur": "Connection Duration",
    "spkts": "Source-to-Destination Packets", "dpkts": "Destination-to-Source Packets",
    "sbytes": "Source-to-Destination Bytes", "dbytes": "Destination-to-Source Bytes",
    "rate": "Packet Rate",
    "sttl": "Source-to-Destination TTL", "dttl": "Destination-to-Source TTL",
    "sload": "Source Load", "dload": "Destination Load",
    "sloss": "Source Packets Lost/Retransmitted", "dloss": "Destination Packets Lost/Retransmitted",
    "sinpkt": "Source Inter-Packet Time", "dinpkt": "Destination Inter-Packet Time",
    "sjit": "Source Jitter", "djit": "Destination Jitter",
    "swin": "Source TCP Window", "dwin": "Destination TCP Window",
    "tcprtt": "TCP Round-Trip Time", "synack": "SYN to SYN-ACK Time", "ackdat": "SYN-ACK to ACK Time",
    "smean": "Source Mean Packet Size", "dmean": "Destination Mean Packet Size",
    "trans_depth": "HTTP Transaction Depth", "response_body_len": "HTTP Response Body Size",
    "ct_srv_src": "Recent Connections, Same Service & Source",
    "ct_state_ttl": "Connections by State & TTL Range",
    "ct_dst_ltm": "Recent Connections, Same Destination",
    "ct_src_dport_ltm": "Recent Connections, Same Source & Dest. Port",
    "ct_dst_sport_ltm": "Recent Connections, Same Dest. & Source Port",
    "ct_dst_src_ltm": "Recent Connections, Same Source & Destination",
    "is_ftp_login": "FTP Login Session", "ct_ftp_cmd": "FTP Command Count",
    "ct_flw_http_mthd": "HTTP Method Flow Count",
    "ct_src_ltm": "Recent Connections, Same Source",
    "ct_srv_dst": "Recent Connections, Same Service & Destination",
    "is_sm_ips_ports": "Same Source & Destination IP/Port",
}


def feature_label(f):
    """'sttl' -> 'Source-to-Destination TTL (sttl)'. Unknown names are returned unchanged."""
    return f"{FEATURE_NAME[f]} ({f})" if f in FEATURE_NAME else f


FEATURE_DESC = {
    "proto": "Transport protocol", "service": "Application service ('-' = none detected)",
    "state": "Connection state (e.g. FIN, INT, CON)", "dur": "Connection duration (seconds)",
    "spkts": "Packets sent by source", "dpkts": "Packets sent by destination",
    "sbytes": "Bytes sent by source", "dbytes": "Bytes sent by destination",
    "rate": "Packets per second", "sttl": "Source time-to-live (TTL) value",
    "dttl": "Destination TTL value", "sload": "Source bits per second",
    "dload": "Destination bits per second", "sloss": "Source packets retransmitted/dropped",
    "dloss": "Destination packets retransmitted/dropped",
    "sinpkt": "Mean time between source packets (ms)", "dinpkt": "Mean time between destination packets (ms)",
    "sjit": "Source jitter (ms)", "djit": "Destination jitter (ms)",
    "swin": "Source TCP window size", "dwin": "Destination TCP window size",
    "tcprtt": "TCP connection setup round-trip time", "synack": "Time between SYN and SYN-ACK",
    "ackdat": "Time between SYN-ACK and ACK", "smean": "Mean packet size sent by source",
    "dmean": "Mean packet size sent by destination", "trans_depth": "HTTP request/response pipeline depth",
    "response_body_len": "Size of HTTP response body",
    "ct_srv_src": "Recent connections with same service and source",
    "ct_state_ttl": "Count based on connection state and TTL ranges",
    "ct_dst_ltm": "Recent connections to the same destination",
    "ct_src_dport_ltm": "Recent connections from same source to same destination port",
    "ct_dst_sport_ltm": "Recent connections to same destination from same source port",
    "ct_dst_src_ltm": "Recent connections between the same source and destination",
    "is_ftp_login": "FTP session with a user login", "ct_ftp_cmd": "Number of FTP commands",
    "ct_flw_http_mthd": "Number of HTTP GET/POST flows",
    "ct_src_ltm": "Recent connections from the same source",
    "ct_srv_dst": "Recent connections with same service and destination",
    "is_sm_ips_ports": "Source and destination IP/port are identical",
}

GROUPS = {
    "Connection basics": ["dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sttl", "dttl",
                          "sload", "dload", "sloss", "dloss"],
    "Timing": ["sinpkt", "dinpkt", "sjit", "djit", "tcprtt", "synack", "ackdat"],
    "TCP / content": ["swin", "dwin", "smean", "dmean", "trans_depth", "response_body_len"],
    "Recent connection counts": ["ct_srv_src", "ct_state_ttl", "ct_dst_ltm", "ct_src_dport_ltm",
                                 "ct_dst_sport_ltm", "ct_dst_src_ltm", "is_ftp_login", "ct_ftp_cmd",
                                 "ct_flw_http_mthd", "ct_src_ltm", "ct_srv_dst", "is_sm_ips_ports"],
}

ATTACK_DESC = {
    "Analysis": "probing and analysis activity such as port scans, spam and HTML file penetration.",
    "Backdoor": "an attempt to bypass normal authentication to gain hidden access to a system.",
    "DoS": "denial of service, trying to make a system or service unavailable by overloading it.",
    "Exploits": "using a known vulnerability in software or an operating system.",
    "Fuzzers": "sending large amounts of random or malformed data to make a program or network crash.",
    "Generic": "a technique that works against a whole class of block ciphers regardless of their design.",
    "Reconnaissance": "gathering information about a target, for example by scanning.",
    "Shellcode": "a small piece of attack code used to take control of a compromised machine.",
    "Worms": "malicious code that copies itself to spread to other computers.",
}

LIMITATIONS = """
**Limitations of these explanations**
- They describe what the **model** relies on, not what an attacker actually did. The model may rely on quirks of the lab where the data was recorded (for example TTL values).
- **Mistakes carry over between steps:** if Step 1 wrongly flags normal traffic as an attack, Step 2 will still assign it an attack type.
- Several attack types (especially DoS, Exploits, Analysis and Backdoor) look very similar in this data, and identical traffic sometimes carries different labels, so Step 2 is much less certain than Step 1.
- **LIME** is an approximation built from random samples. It can change with the random seed, and a low R² means the approximation is poor for this record.
- **SHAP** depends on the background data it compares against. When features are strongly related (e.g. bytes and load), credit can be split between them somewhat arbitrarily.
- Step 2 explanations may be on a **raw score** scale rather than probability. Directions and rankings are meaningful there, but the sizes are not percentages.
- The **consensus view** is a summary of both methods, not a third explanation method.
- Contributions are **not causal**, and the model was trained on 2015 lab traffic (UNSW-NB15), so it may not transfer to other networks.
"""

CONSENSUS_TEXT = """
**How the consensus view is built**
1. Each method's contributions are converted to **shares of its total attribution**, so SHAP and LIME are on the same scale.
2. **Importance** is the weighted average of each method's **absolute** shares: `(1 − w) × |SHAP| + w × |LIME|`, with **w = 0.5** by default so neither method gets an advantage. SHAP's exact reconstruction is guaranteed by its design, so it does not prove SHAP's feature ranking is more meaningful than LIME's. Absolute values are used so that a feature both methods consider crucial cannot disappear just because they disagree on its direction.
3. You can move the balance with the sidebar slider. If the top features stay the same across the slider, the explanation does not depend on which method you trust more.
4. **Direction** is shown separately: towards or away from the explained class when the methods agree (or only one finds the feature important), and **contested** when both consider it important but disagree on direction. Contested features appear as grey hatched bars.
5. Each feature is labelled **Agree**, **Conflict**, **SHAP only**, **LIME only** or **Negligible** (below 1% of the total in both methods).
6. **Reliability** uses LIME's local R² as a warning rather than a weight. It is High when there are no conflicts in the top 3, top-3 agreement is at least 2/3 and LIME R² is at least 0.5. It is Medium when there are no conflicts and the methods partly agree or LIME fits well, and Low otherwise.

The consensus is a summary to make the two explanations easier to read. It is not a third explanation method, and it does not add up exactly to the model output the way SHAP does.
"""