function updatedModel = updateModel(theoryModel, idModel)
    % updateModel - Updates theoretical model with identified parameters
    updatedModel = theoryModel;
    updatedModel.k = idModel.k;
    updatedModel.fn = idModel.fn;
    updatedModel.c = idModel.c;
end
