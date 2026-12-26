# G8: misspecification probes (descriptive, pre-registered)

| network            | condition   |   seed |   events |   real_3day |   F1_at_kE |   dir_acc_true |   secs |
|:-------------------|:------------|-------:|---------:|------------:|-----------:|---------------:|-------:|
| 24V_439N_Microwave | base        |      0 |    34794 |       34948 |      0.956 |          1     |     12 |
| 24V_439N_Microwave | base        |      1 |    35440 |       34948 |      0.927 |          0.985 |     12 |
| 24V_439N_Microwave | base        |      2 |    35287 |       34948 |      0.905 |          0.942 |     12 |
| 24V_439N_Microwave | wrongDAG    |      0 |    35025 |       34948 |      0.431 |          0.591 |     13 |
| 24V_439N_Microwave | wrongDAG    |      1 |    35947 |       34948 |      0.416 |          0.526 |     14 |
| 24V_439N_Microwave | wrongDAG    |      2 |    35971 |       34948 |      0.431 |          0.54  |     13 |
| 24V_439N_Microwave | bursty      |      0 |    31492 |       34948 |      0.891 |          0.971 |     15 |
| 24V_439N_Microwave | bursty      |      1 |    36888 |       34948 |      0.891 |          0.942 |     21 |
| 24V_439N_Microwave | bursty      |      2 |    28917 |       34948 |      0.912 |          0.956 |     16 |
| 24V_439N_Microwave | kernel      |      0 |    34835 |       34948 |      0.934 |          1     |     13 |
| 24V_439N_Microwave | kernel      |      1 |    35325 |       34948 |      0.949 |          1     |     13 |
| 24V_439N_Microwave | kernel      |      2 |    35275 |       34948 |      0.956 |          1     |     13 |
| 24V_439N_Microwave | res1s       |      0 |    34794 |       34948 |      0.964 |          1     |     13 |
| 24V_439N_Microwave | res1s       |      1 |    35440 |       34948 |      0.92  |          0.956 |     13 |
| 24V_439N_Microwave | res1s       |      2 |    35287 |       34948 |      0.825 |          0.839 |     12 |
| 24V_439N_Microwave | repeats     |      0 |    35327 |       34948 |      0.788 |          0.912 |     24 |
| 24V_439N_Microwave | repeats     |      1 |    36096 |       34948 |      0.73  |          0.854 |     26 |
| 24V_439N_Microwave | repeats     |      2 |    35138 |       34948 |      0.774 |          0.927 |     24 |
| 25V_474N_Microwave | base        |      0 |    27678 |       27509 |      0.905 |          0.98  |     10 |
| 25V_474N_Microwave | base        |      1 |    28186 |       27509 |      0.953 |          1     |     10 |
| 25V_474N_Microwave | base        |      2 |    27985 |       27509 |      0.939 |          0.993 |     11 |
| 25V_474N_Microwave | wrongDAG    |      0 |    28039 |       27509 |      0.419 |          0.568 |     11 |
| 25V_474N_Microwave | wrongDAG    |      1 |    28117 |       27509 |      0.405 |          0.595 |     11 |
| 25V_474N_Microwave | wrongDAG    |      2 |    28304 |       27509 |      0.432 |          0.595 |     11 |
| 25V_474N_Microwave | bursty      |      0 |    23815 |       27509 |      0.838 |          0.919 |     12 |
| 25V_474N_Microwave | bursty      |      1 |    28885 |       27509 |      0.878 |          0.946 |     16 |
| 25V_474N_Microwave | bursty      |      2 |    18135 |       27509 |      0.912 |          0.986 |      9 |
| 25V_474N_Microwave | kernel      |      0 |    27830 |       27509 |      0.912 |          0.986 |     11 |
| 25V_474N_Microwave | kernel      |      1 |    28106 |       27509 |      0.946 |          1     |     11 |
| 25V_474N_Microwave | kernel      |      2 |    28006 |       27509 |      0.932 |          0.993 |     10 |
| 25V_474N_Microwave | res1s       |      0 |    27678 |       27509 |      0.946 |          1     |     10 |
| 25V_474N_Microwave | res1s       |      1 |    28186 |       27509 |      0.953 |          1     |     11 |
| 25V_474N_Microwave | res1s       |      2 |    27985 |       27509 |      0.953 |          1     |     10 |
| 25V_474N_Microwave | repeats     |      0 |    28007 |       27509 |      0.608 |          0.696 |     20 |
| 25V_474N_Microwave | repeats     |      1 |    27954 |       27509 |      0.655 |          0.77  |     19 |
| 25V_474N_Microwave | repeats     |      2 |    28458 |       27509 |      0.703 |          0.804 |     20 |

Mean F1 at k=|E|:

| condition   |   24V_439N_Microwave |   25V_474N_Microwave |
|:------------|---------------------:|---------------------:|
| base        |                0.929 |                0.932 |
| bursty      |                0.898 |                0.876 |
| kernel      |                0.946 |                0.93  |
| repeats     |                0.764 |                0.655 |
| res1s       |                0.903 |                0.95  |
| wrongDAG    |                0.426 |                0.419 |

Can explain the gap alone (mean F1 <= 0.40 on both): **none**
Not sufficient alone (mean F1 >= 0.80 on both): ['base', 'bursty', 'kernel', 'res1s']