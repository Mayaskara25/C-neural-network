BLOOD ?= blood

TARGETS = trainer_test backprop_test layer_test model_test matrix_test csv_test house_price_test xor_test load_model_test forward_kinematics_test

trainer_test:
	$(BLOOD) build blood_nn.trainer_test.main -o $@

backprop_test:
	$(BLOOD) build blood_nn.backprop_test.main -o $@

layer_test:
	$(BLOOD) build blood_nn.layer_test.main -o $@

model_test:
	$(BLOOD) build blood_nn.model_test.main -o $@

matrix_test:
	$(BLOOD) build blood_nn.matrix_test.main -o $@

csv_test:
	$(BLOOD) build blood_nn.csv_test.main -o $@

house_price_test:
	$(BLOOD) build blood_nn.house_price_test.main -o $@

xor_test:
	$(BLOOD) build blood_nn.xor_test.main -o $@

load_model_test:
	$(BLOOD) build blood_nn.load_model_test.main -o $@

forward_kinematics_test:
	$(BLOOD) build blood_nn.forward_kinematics_test.main -o $@

all: $(TARGETS)

clean:
	rm -f $(TARGETS)

.PHONY: all clean $(TARGETS)
