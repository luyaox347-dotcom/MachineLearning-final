import argparse

from src.preprocessing import run_preprocessing
from src.data_analysis import run_data_analysis
from src.train import run_training
from src.evaluate import run_evaluation
from src.robustness import run_robustness
from src.loss_curve import run_loss_curve_analysis


def run_all():
    print("\n==============================")
    print("Dry Bean Classification Project")
    print("==============================")

    print("\nStep 1: Data preprocessing")
    run_preprocessing()

    print("\nStep 2: Data analysis")
    run_data_analysis()

    print("\nStep 3: Model training")
    run_training()

    print("\nStep 4: Model evaluation")
    run_evaluation()

    print("\nStep 5: Robustness analysis")
    run_robustness()

    print("\nStep 6: Loss curve analysis")
    run_loss_curve_analysis()

    print("\n==============================")
    print("All tasks finished successfully.")
    print("==============================")


def main():
    parser = argparse.ArgumentParser(
        description="Dry Bean Dataset Machine Learning Project"
    )

    parser.add_argument(
        "--step",
        type=str,
        default="all",
        choices=[
            "all",
            "preprocess",
            "analysis",
            "train",
            "evaluate",
            "robustness",
            "loss"
        ],
        help="Choose which step to run."
    )

    args = parser.parse_args()

    if args.step == "all":
        run_all()

    elif args.step == "preprocess":
        run_preprocessing()

    elif args.step == "analysis":
        run_data_analysis()

    elif args.step == "train":
        run_training()

    elif args.step == "evaluate":
        run_evaluation()

    elif args.step == "robustness":
        run_robustness()

    elif args.step == "loss":
        run_loss_curve_analysis()


if __name__ == "__main__":
    main()