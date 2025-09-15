import re
from typing import List, Union
from dragon_baseline import DragonBaseline

class DragonSubmission(DragonBaseline):
    def __init__(self, **kwargs):
        # Example of how to adapt the DRAGON baseline to use a different model
        """
        Adapt the DRAGON baseline to use the joeranbosma/dragon-roberta-base-mixed-domain model.
        Note: when changing the model, update the Dockerfile to pre-download that model.
        """
        super().__init__(**kwargs)
        self.model_kwargs.update({
            "model_name_or_path": "joeranbosma/dragon-bert-base-mixed-domain",
            "per_device_train_batch_size": 4,
            "gradient_accumulation_steps": 2,
            "gradient_checkpointing": False,
            "max_seq_length": 512,
            "learning_rate": 5e-05,
            "lr_scheduler_type": "constant",
            "save_total_limit": 1,
            "warmup_ratio": 0,
            "num_train_epochs": 15,

            "dataloader_drop_last": True,
            "group_by_length": True,

            # precision/math
            "optim": "adamw_torch_fused",
            # "torch_compile": True,
            # "torch_compile_mode": "reduce-overhead",
            # "bf16" : True,

            # logging/checkpointing
            "logging_steps": 1000,
            "save_strategy": "best",
            "save_only_model": True,
            "load_best_model_at_end": True,
            "metric_for_best_model": "dragon",
            "greater_is_better": True,
            "use_mps_device" : True
        })
            

    def custom_text_cleaning(self, text: Union[str, List[str]]) -> Union[str, List[str]]:
        """
        Perform custom text cleaning on the input text.

        Args:
            text (Union[str, List[str]]): The input text to be cleaned. It can be a string or a list of strings.

        Returns:
            Union[str, List[str]]: The cleaned text. If the input is a string, the cleaned string is returned.
            If the input is a list of strings, a list of cleaned strings is returned.

        """
        if isinstance(text, str):
            # Remove HTML tags and URLs:
            text = re.sub(r"<.*?>", "", text)
            text = re.sub(r"http\S+", "", text)

            return text
        else:
            # If text is a list, apply the function to each element
            return [self.custom_text_cleaning(t) for t in text]

    def preprocess(self):
        # Example of how to adapt the DRAGON baseline to use a different preprocessing function
        super().preprocess()

        # Uncomment the following lines to use the custom_text_cleaning function
        # for df in [self.df_train, self.df_val, self.df_test]:
        #     df[self.task.input_name] = df[self.task.input_name].map(self.custom_text_cleaning)


if __name__ == "__main__":
    DragonSubmission().process()
