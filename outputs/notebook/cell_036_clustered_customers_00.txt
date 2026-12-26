   customerID  gender  SeniorCitizen Partner Dependents  tenure PhoneService  \
0  7590-VHVEG  Female              0     Yes         No       1           No   
1  5575-GNVDE    Male              0      No         No      34          Yes   
2  3668-QPYBK    Male              0      No         No       2          Yes   
3  7795-CFOCW    Male              0      No         No      45           No   
4  9237-HQITU  Female              0      No         No       2          Yes   
5  9305-CDSKC  Female              0      No         No       8          Yes   
6  1452-KIOVK    Male              0      No        Yes      22          Yes   
7  6713-OKOMC  Female              0      No         No      10           No   
8  7892-POOKP  Female              0     Yes         No      28          Yes   
9  6388-TABGU    Male              0      No        Yes      62          Yes   

      MultipleLines InternetService OnlineSecurity  ... StreamingMovies  \
0  No phone service             DSL             No  ...              No   
1                No             DSL            Yes  ...              No   
2                No             DSL            Yes  ...              No   
3  No phone service             DSL            Yes  ...              No   
4                No     Fiber optic             No  ...              No   
5               Yes     Fiber optic             No  ...             Yes   
6               Yes     Fiber optic             No  ...              No   
7  No phone service             DSL            Yes  ...              No   
8               Yes     Fiber optic             No  ...             Yes   
9                No             DSL            Yes  ...              No   

         Contract PaperlessBilling              PaymentMethod MonthlyCharges  \
0  Month-to-month              Yes           Electronic check          29.85   
1        One year               No               Mailed check          56.95   
2  Month-to-month              Yes               Mailed check          53.85   
3        One year               No  Bank transfer (automatic)          42.30   
4  Month-to-month              Yes           Electronic check          70.70   
5  Month-to-month              Yes           Electronic check          99.65   
6  Month-to-month              Yes    Credit card (automatic)          89.10   
7  Month-to-month               No               Mailed check          29.75   
8  Month-to-month              Yes           Electronic check         104.80   
9        One year               No  Bank transfer (automatic)          56.15   

  TotalCharges Churn total_service     client_type  Cluster  
0        29.85    No             1      Short_Term        1  
1      1889.50    No             3        Mid_Term        1  
2       108.15   Yes             3      Short_Term        1  
3      1840.75    No             3       Long_Term        1  
4       151.65   Yes             1      Short_Term        1  
5       820.50   Yes             4      Short_Term        1  
6      1949.40    No             3        Mid_Term        1  
7       301.90    No             1      Short_Term        1  
8      3046.05   Yes             5        Mid_Term        0  
9      3487.95    No             3  Very_Long_Term        1  

[10 rows x 24 columns]