function fn = theoreticalFrequency(k, m)
    % theoreticalFrequency - Calculates theoretical natural frequency
    wn = sqrt(k / m);
    fn = wn / (2*pi);
end
